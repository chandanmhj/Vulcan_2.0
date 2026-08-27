"""
Generates fraud transactions as explicit, graded deviations from real
entities' own baselines -- not arbitrary noise. Each fraud type is a
distinct, named pattern with a controllable difficulty (how far from
normal it deviates), so the resulting precision/recall numbers reflect a
genuine spread of easy/medium/hard cases rather than trivially-separable
fraud.
"""

import numpy as np
import pandas as pd

from .entities import PAYMENT_METHODS
from .transactions import WINDOW_START, WINDOW_DAYS

FRAUD_TYPES = [
    "velocity_abuse",
    "ring_collusion",
    "category_mismatch",
    "geo_impossible",
    "stolen_card_testing",
]

DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
DIFFICULTY_WEIGHTS = [0.4, 0.4, 0.2]  # more easy/medium than hard, still a real spread


FRAUD_TELL_FIELDS = {
    "velocity_abuse": ["user_txn_count_1h", "user_txn_count_24h", "user_txn_sum_24h", "user_distinct_merchants_24h"],
    "ring_collusion": ["shared_device_count_network", "shared_ip_count_network", "shared_card_count_network",
                        "ring_cluster_score", "device_linked_flagged_accounts"],
    "category_mismatch": ["amount", "category_mismatch_flag"],
    "geo_impossible": ["geo_distance_from_home_km", "geo_mismatch_flag", "ip_country_mismatch_flag", "device_change_flag"],
    "stolen_card_testing": ["amount", "is_first_time_pair", "user_distinct_merchants_24h",
                             "device_change_flag", "network_asn_risk_tier"],
}


def _select_active_tells(fraud_type, difficulty, rng):
    """Which of this fraud type's characteristic fields actually get
    perturbed for THIS instance. Easy/medium show the full signature (all
    tell fields move together -- genuinely obvious). Hard cases show only a
    random subset -- no fixed joint signature for the model to memorize,
    which is what makes them genuinely hard rather than just numerically
    smaller. A further ~10% of hard cases show NONE of the tells at all --
    an honest noise floor: fraud that structurally cannot be caught from
    these features, which is real, defensible "exception list" material
    rather than a gap to hide."""
    all_fields = FRAUD_TELL_FIELDS[fraud_type]
    if difficulty in ("easy", "medium"):
        return set(all_fields)
    if rng.random() < 0.10:
        return set()  # true noise floor
    n_active = max(1, int(len(all_fields) * rng.uniform(0.35, 0.65)))
    return set(rng.choice(all_fields, size=n_active, replace=False))
def _severity_for_difficulty(difficulty, rng):
    """Returns a deviation-magnitude multiplier: easy = obvious, hard = subtle.

    Hard's range was tightened (was 1.2-2.5) so it actually lands inside the
    benign-noise zone now injected into legitimate transactions (see
    transactions.py::_inject_ambiguous_noise_raw) instead of merely being a
    smaller version of an already-separable pattern."""
    if difficulty == "easy":
        return rng.uniform(5, 9)
    if difficulty == "medium":
        return rng.uniform(2.5, 5)
    return rng.uniform(1.0, 1.6)  # hard: genuinely overlaps with benign noise


def generate_fraud_transactions(merchants_df, users_df, legit_df, n_fraud, seed=200):
    rng = np.random.default_rng(seed)
    merchants_indexed = merchants_df.set_index("merchant_id")
    ring_merchants = merchants_df[merchants_df["is_ring_member"]]["merchant_id"].values
    if len(ring_merchants) < 2:
        ring_merchants = merchants_df["merchant_id"].values[:10]

    # sample N real legitimate transactions as templates -- this is what
    # guarantees a fraud row's UNTOUCHED fields are statistically identical
    # to real legit data, instead of being drawn from a separate, mismatched
    # distribution (the leak we just found and are fixing).
    template_rows = legit_df.sample(n=n_fraud, replace=True, random_state=seed).reset_index(drop=True)

    rows = []
    per_type = n_fraud // len(FRAUD_TYPES)
    remainder = n_fraud - per_type * len(FRAUD_TYPES)
    counts = {ft: per_type for ft in FRAUD_TYPES}
    counts[FRAUD_TYPES[0]] += remainder

    txn_counter = 0
    template_cursor = 0

    for fraud_type, n in counts.items():
        difficulties = rng.choice(DIFFICULTY_LEVELS, size=n, p=DIFFICULTY_WEIGHTS)
        target_users = rng.choice(users_df["user_id"].values, size=n)
        offsets_days = rng.uniform(0, WINDOW_DAYS, size=n)
        timestamps = WINDOW_START + pd.to_timedelta(offsets_days, unit="D")

        for i in range(n):
            difficulty = difficulties[i]
            severity = _severity_for_difficulty(difficulty, rng)
            uid = target_users[i]
            template = template_rows.iloc[template_cursor]
            template_cursor += 1

            row = _base_fraud_row(rng, merchants_indexed, merchants_df, uid, timestamps[i], template)
            row["difficulty"] = difficulty
            row["fraud_type"] = fraud_type
            row["is_fraud"] = 1
            row["is_trap_case"] = 0
            row["action_label"] = "auto_flag" if difficulty == "easy" else "escalate"

            active_tells = _select_active_tells(fraud_type, difficulty, rng)

            if fraud_type == "velocity_abuse":
                # scales continuously with severity now -- hard cases (severity
                # ~1.0-1.6) land around 1.5-4 events/hr, overlapping the benign
                # "shopping spree" noise injected into legit transactions.
                # Only fields in active_tells actually get overridden -- for a
                # hard case, that might be just count_1h, leaving sum_24h and
                # distinct_merchants at their normal baseline values.
                if "user_txn_count_1h" in active_tells:
                    row["user_txn_count_1h"] = float(rng.uniform(1.5 * severity, 1.5 * severity + severity * 2))
                if "user_txn_count_24h" in active_tells:
                    row["user_txn_count_24h"] = row["user_txn_count_1h"] + rng.uniform(1, 6)
                if "user_txn_sum_24h" in active_tells:
                    row["user_txn_sum_24h"] = row["amount"] * max(row["user_txn_count_24h"], 1) * rng.uniform(0.6, 1.0)
                if "user_distinct_merchants_24h" in active_tells:
                    row["user_distinct_merchants_24h"] = rng.uniform(1, 3)

            elif fraud_type == "ring_collusion":
                # only route to the small ring-merchant pool if a ring-specific
                # signal is actually active. Routing there unconditionally --
                # even for noise-floor cases -- turns merchant_tenure_days into
                # a de facto identity fingerprint for a ~45-merchant pool, which
                # the model can memorize regardless of whether any real ring
                # signal is present. That's a leak, not a hard case.
                ring_signals_active = active_tells & {
                    "shared_device_count_network", "shared_ip_count_network",
                    "shared_card_count_network", "ring_cluster_score", "device_linked_flagged_accounts",
                }
                if ring_signals_active:
                    row["merchant_id"] = rng.choice(ring_merchants)
                    m = merchants_indexed.loc[row["merchant_id"]]
                    row["merchant_category"] = m["merchant_category"]
                # hard cases (severity ~1.0-1.6) now land around 2-5 shared
                # devices, overlapping the benign device-sharing noise
                if "shared_device_count_network" in active_tells:
                    row["shared_device_count_network"] = int(rng.uniform(1 + severity, 1 + severity * 2.5))
                if "shared_ip_count_network" in active_tells:
                    row["shared_ip_count_network"] = int(rng.uniform(1 + severity * 0.7, 1 + severity * 1.8))
                if "shared_card_count_network" in active_tells:
                    row["shared_card_count_network"] = int(rng.uniform(1, 1 + severity))
                if "ring_cluster_score" in active_tells:
                    row["ring_cluster_score"] = min(1.0, 0.15 + severity * 0.1)
                if "device_linked_flagged_accounts" in active_tells:
                    row["device_linked_flagged_accounts"] = int(rng.uniform(0, severity))

            elif fraud_type == "category_mismatch":
                # amount inconsistent with the merchant's own declared category baseline.
                # severity is capped here (log-scale is exponential -- an uncapped
                # multiplier blows up to unrealistic billions within a few steps).
                if "amount" in active_tells:
                    m = merchants_indexed.loc[row["merchant_id"]]
                    capped_severity = min(severity, 3.0)
                    off_mu = m["amount_log_mu"] + capped_severity * 0.7
                    raw_amount = float(rng.lognormal(mean=off_mu, sigma=m["amount_log_sigma"]))
                    row["amount"] = min(raw_amount, 5_000_000.0)  # hard safety cap, INR
                if "category_mismatch_flag" in active_tells:
                    # PROBABILISTIC, not deterministic -- a hard-coded 1:1 flag-to-label
                    # tie is a leak (the model just reads the flag instead of learning
                    # the pattern). Fires more reliably at high severity, genuinely
                    # unreliable at hard severity.
                    row["category_mismatch_flag"] = bool(rng.random() < min(0.95, 0.35 + severity * 0.15))

            elif fraud_type == "geo_impossible":
                # hard cases (severity ~1.0-1.6) now land around 100-580km,
                # overlapping the benign "business travel" noise range (50-400km)
                if "geo_distance_from_home_km" in active_tells:
                    row["geo_distance_from_home_km"] = float(rng.uniform(100 * severity, 100 * severity + severity * 300))
                if "geo_mismatch_flag" in active_tells:
                    row["geo_mismatch_flag"] = bool(rng.random() < min(0.95, 0.3 + severity * 0.15))
                if "ip_country_mismatch_flag" in active_tells:
                    row["ip_country_mismatch_flag"] = bool(rng.random() < 0.25 + severity * 0.05)
                if "device_change_flag" in active_tells:
                    row["device_change_flag"] = bool(rng.random() < min(0.95, 0.35 + severity * 0.12))

            elif fraud_type == "stolen_card_testing":
                if "amount" in active_tells:
                    row["amount"] = float(rng.uniform(1, 50) / severity)  # small "test" amounts
                if "is_first_time_pair" in active_tells:
                    row["is_first_time_pair"] = True
                if "user_distinct_merchants_24h" in active_tells:
                    row["user_distinct_merchants_24h"] = float(rng.uniform(1.5, 1.5 + severity * 2))
                if "device_change_flag" in active_tells:
                    row["device_change_flag"] = bool(rng.random() < min(0.95, 0.35 + severity * 0.12))
                if "network_asn_risk_tier" in active_tells:
                    row["network_asn_risk_tier"] = "high" if severity > 3 else "medium"

            # recompute merchant-relative z-score after any amount/merchant edits
            m = merchants_indexed.loc[row["merchant_id"]]
            row["amount_zscore_vs_merchant_baseline"] = (
                np.log(max(row["amount"], 0.01)) - m["amount_log_mu"]
            ) / m["amount_log_sigma"]
            row["merchant_tenure_days"] = m["tenure_days"]

            row["transaction_id"] = f"F{txn_counter:08d}"
            txn_counter += 1
            rows.append(row)

    return pd.DataFrame(rows)


def _base_fraud_row(rng, merchants_indexed, merchants_df, uid, timestamp, template):
    """Builds a fraud row's baseline from a REAL legitimate transaction
    template, not independently-sampled distributions. Only user_id,
    merchant_id (for non-ring types), amount, and timestamp are freshly
    assigned here -- every other field (velocity counts, tenure, device/geo
    baseline, is_first_time_pair, etc.) is copied straight from the
    template, so it's statistically indistinguishable from real legit data
    unless a fraud type's active tell deliberately overrides it."""
    mid = rng.choice(merchants_df["merchant_id"].values)
    m = merchants_indexed.loc[mid]
    amount = float(rng.lognormal(mean=m["amount_log_mu"], sigma=m["amount_log_sigma"]))

    row = template.to_dict()
    row.update({
        "user_id": uid,
        "merchant_id": mid,
        "merchant_category": m["merchant_category"],
        "amount": round(amount, 2),
        "timestamp": timestamp,
        "hour_of_day": timestamp.hour,
        "day_of_week": timestamp.day_name(),
        "merchant_tenure_days": m["tenure_days"],
    })
    return row