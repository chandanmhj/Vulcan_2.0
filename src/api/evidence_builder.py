"""
The actual disclosure boundary. Takes one attribution vector (from the
explanation head) plus the raw feature values for one transaction, and
produces TWO evidence packages -- filtered BEFORE any LLM call, not by
asking a model to hold something back after the fact.

  build_evidence_package(..., audience="user")      -> sanitized
  build_evidence_package(..., audience="evaluator")  -> full detail

A restricted feature is not just excluded from the text; it never enters
the returned data structure at all for audience="user" -- there is
nothing for a downstream LLM prompt to accidentally reference, because it
was never given the information in the first place.
"""

import json
import os

from src.api.sensitivity_taxonomy import (
    ALL_FEATURE_NAMES, SENSITIVITY_TAGS, DISPLAY_LABELS,
)
from src.models.feature_list import NUMERIC_FEATURES

BANDS_PATH = os.path.join(os.path.dirname(__file__), "band_thresholds.json")

BAND_LABELS = ["much lower than usual", "lower than usual", "typical", "higher than usual", "much higher than usual"]


def _load_bands():
    if not os.path.exists(BANDS_PATH):
        raise FileNotFoundError(
            f"No band thresholds found at {BANDS_PATH}. "
            f"Run `python -m src.api.compute_bands` first."
        )
    with open(BANDS_PATH) as f:
        return json.load(f)


def _json_safe(value, is_numeric):
    """Converts a pandas/numpy scalar into a plain Python type FastAPI/JSON
    can serialize -- numpy.bool_, numpy.int64, etc. all fail silently
    inside nested dicts otherwise (they don't raise until the response is
    actually being serialized, which is a confusing place to debug this)."""
    if is_numeric:
        return float(value)
    return str(value)  # covers numpy.bool_, numpy.str_, plain strings alike
def _band_value(feature_name, value, bands):
    """Converts a raw numeric value into one of 5 qualitative tiers, using
    real training-data percentiles for that specific feature -- never the
    raw number itself, even though this feature is 'safe.'"""
    if feature_name not in bands:
        return None  # not a banded numeric feature (e.g. it's categorical)
    b = bands[feature_name]
    if value < b["p25"]:
        return BAND_LABELS[0] if value < b["p25"] * 0.5 else BAND_LABELS[1]
    elif value < b["p50"]:
        return BAND_LABELS[1]
    elif value < b["p75"]:
        return BAND_LABELS[2]
    elif value < b["p95"]:
        return BAND_LABELS[3]
    else:
        return BAND_LABELS[4]


def build_evidence_package(attribution, raw_values, audience, top_k=6, bands=None):
    """
    attribution: array-like, length == len(ALL_FEATURE_NAMES) -- the
        explanation head's output for ONE transaction.
    raw_values: dict {feature_name: value} -- this transaction's actual
        feature values (numeric or categorical).
    audience: "user" or "evaluator".
    top_k: how many of the most-attributed features to include (ranked by
        |attribution|, restricted ones already excluded before ranking for
        audience="user" -- so a restricted feature never "steals a slot"
        from the safe features a merchant would otherwise see).

    Returns a list of evidence items, each a dict with at minimum
    {feature, label, contribution_direction}. audience="evaluator" also
    includes {raw_value, attribution_value}. audience="user" includes
    {band} instead of any raw number.
    """
    if audience not in ("user", "evaluator"):
        raise ValueError(f"audience must be 'user' or 'evaluator', got {audience!r}")

    if bands is None and audience == "user":
        bands = _load_bands()

    # pair each feature with its attribution, apply the sensitivity filter
    # BEFORE ranking -- this is what "filtered before generation" means
    # concretely: a restricted feature is removed from consideration here,
    # not asked to be omitted by a downstream LLM prompt later.
    candidates = []
    for i, (name, tag) in enumerate(zip(ALL_FEATURE_NAMES, SENSITIVITY_TAGS)):
        if audience == "user" and tag == "restricted":
            continue  # never enters the candidate pool at all
        candidates.append((name, tag, float(attribution[i])))

    candidates.sort(key=lambda x: abs(x[2]), reverse=True)
    top = candidates[:top_k]

    evidence = []
    for name, tag, attr_value in top:
        direction = "increased" if attr_value > 0 else "decreased"
        item = {
            "feature": name,
            "label": DISPLAY_LABELS.get(name, name),
            "contribution_direction": direction,
        }
        if audience == "evaluator":
            item["raw_value"] = _json_safe(raw_values.get(name), name in NUMERIC_FEATURES)
            item["attribution_value"] = attr_value
            item["sensitivity"] = tag
        else:  # user
            raw_val = raw_values.get(name)
            # band by SCHEMA membership (is this feature numeric?), not by
            # guessing from the runtime value's type -- numpy.int64 fails
            # isinstance(x, int) on most platforms, which silently let raw
            # integer values (like tenure in days) slip through unbanded.
            if name in NUMERIC_FEATURES:
                band = _band_value(name, float(raw_val), bands)
                item["band"] = band
            else:  # genuinely categorical -- the value itself is what's safe to show
                item["value"] = str(raw_val)
        evidence.append(item)

    return evidence


def assert_no_restricted_leak(evidence_package):
    """The mechanical guarantee: run this over any user-facing evidence
    package and it will raise if a single restricted feature snuck through,
    OR if a numeric feature slipped through unbanded (shown as a raw
    'value' instead of a qualitative 'band') -- both are leaks of exact
    figures a merchant shouldn't see, just via different code paths.
    Used directly by the sanitization test suite (next file to build)."""
    restricted_names = {name for name, tag in zip(ALL_FEATURE_NAMES, SENSITIVITY_TAGS) if tag == "restricted"}
    for item in evidence_package:
        if item["feature"] in restricted_names:
            raise AssertionError(f"LEAK: restricted feature '{item['feature']}' found in user-facing evidence")
        if "raw_value" in item or "attribution_value" in item:
            raise AssertionError(f"LEAK: exact value/attribution found in user-facing evidence for '{item['feature']}'")
        if item["feature"] in NUMERIC_FEATURES and "value" in item:
            raise AssertionError(
                f"LEAK: numeric feature '{item['feature']}' shown as raw 'value' "
                f"instead of a band -- banding logic was bypassed for this feature."
            )
    return True