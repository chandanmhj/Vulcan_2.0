"""
The provable guarantee, not a claim: runs the evidence builder across a
large batch of real transactions and asserts, mechanically, that:
  1. No restricted feature ever appears in user-facing evidence
  2. No numeric feature ever appears as a raw value (must be banded)
  3. The evaluator package genuinely contains more detail than the user
     package (catches a future bug where both packages accidentally
     become identical/watered-down)

Run:
    pytest tests/test_sanitization.py -v
"""

import os
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer
from src.models.feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.api.evidence_builder import build_evidence_package, assert_no_restricted_leak
from src.api.sensitivity_taxonomy import SENSITIVITY_TAGS, ALL_FEATURE_NAMES

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")
BATCH_SIZE = 3000  # large enough to be a real stress test, not a token-cost concern (no LLM calls here)


@pytest.fixture(scope="module")
def loaded_model_and_data():
    device = torch.device("cpu")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=None)
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), low_memory=False).reset_index(drop=True)

    ckpt_path = os.path.join(CHECKPOINT_DIR, "model_small_with_explainer.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=ckpt.get("config_name", "small"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n = min(BATCH_SIZE, len(val_df))
    with torch.no_grad():
        out = model(val_ds.numeric[:n], val_ds.categorical[:n])
        attributions = out["attribution"].numpy()

    return val_df.iloc[:n].reset_index(drop=True), attributions


def _raw_values_for_row(df, i):
    return {f: df.iloc[i][f] for f in NUMERIC_FEATURES + CATEGORICAL_FEATURES}


def test_no_restricted_leak_across_large_batch(loaded_model_and_data):
    """The headline guarantee: zero restricted-feature leaks across a real,
    large batch -- not a single hand-picked example."""
    df, attributions = loaded_model_and_data
    failures = []
    for i in range(len(df)):
        raw_values = _raw_values_for_row(df, i)
        evidence = build_evidence_package(attributions[i], raw_values, audience="user")
        try:
            assert_no_restricted_leak(evidence)
        except AssertionError as e:
            failures.append((i, str(e)))

    assert len(failures) == 0, (
        f"{len(failures)} / {len(df)} transactions leaked restricted or unbanded "
        f"data into user-facing evidence. First failure: {failures[0] if failures else None}"
    )


def test_evaluator_package_has_strictly_more_detail(loaded_model_and_data):
    """Catches a future bug where someone accidentally makes both audiences
    identical (defeats the entire point of having two packages)."""
    df, attributions = loaded_model_and_data
    n_checked = min(500, len(df))
    for i in range(n_checked):
        raw_values = _raw_values_for_row(df, i)
        user_evidence = build_evidence_package(attributions[i], raw_values, audience="user")
        eval_evidence = build_evidence_package(attributions[i], raw_values, audience="evaluator")

        for item in eval_evidence["items"]:
            assert "attribution_value" in item, (
                f"Evaluator evidence for row {i} is missing exact attribution values -- "
                f"has it accidentally been sanitized like the user package?"
            )

        for item in user_evidence["items"]:
            assert "attribution_value" not in item and "raw_value" not in item, (
                f"User evidence for row {i} contains exact values -- sanitization was bypassed."
            )


def test_restricted_features_can_appear_in_evaluator_package(loaded_model_and_data):
    """Sanity check the OTHER direction: evaluator package should be able to
    include restricted features when they're genuinely top-attributed --
    if this never happens across a large batch, the evaluator package is
    silently over-filtering too, defeating its purpose."""
    df, attributions = loaded_model_and_data
    restricted_names = {name for name, tag in zip(ALL_FEATURE_NAMES, SENSITIVITY_TAGS) if tag == "restricted"}

    saw_a_restricted_feature = False
    n_checked = min(1000, len(df))
    for i in range(n_checked):
        raw_values = _raw_values_for_row(df, i)
        eval_evidence = build_evidence_package(attributions[i], raw_values, audience="evaluator", top_k=6)
        if any(item["feature"] in restricted_names for item in eval_evidence["items"]):
            saw_a_restricted_feature = True
            break

    assert saw_a_restricted_feature, (
        "No restricted feature appeared in ANY evaluator-facing package across "
        f"{n_checked} transactions -- the evaluator package may be over-filtering."
    )


def test_taxonomy_coverage_is_complete():
    """Every feature the model actually uses must have an explicit
    sensitivity tag -- this mirrors the import-time check in
    sensitivity_taxonomy.py, run here as an explicit, reportable test."""
    all_model_features = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    tagged_features = set(ALL_FEATURE_NAMES)
    assert all_model_features == tagged_features, (
        f"Mismatch between model features and tagged features: "
        f"{all_model_features.symmetric_difference(tagged_features)}"
    )