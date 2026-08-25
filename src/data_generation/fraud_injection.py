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


def _severity_for_difficulty(difficulty, rng):
    """Returns a deviation-magnitude multiplier: easy = obvious, hard = subtle."""
    if difficulty == "easy":
        return rng.uniform(5, 9)
    if difficulty == "medium":
        return rng.uniform(2.5, 5)
    return rng.uniform(1.2, 2.5)  # hard: genuinely ambiguous


def generate_fraud_transactions(merchants_df, users_df, n_fraud, seed=200):
    rng = np.random.default_rng(seed)
    merchants_indexed = merchants_df.set_index("merchant_id")
    ring_merchants = merchants_df[merchants_df["is_ring_member"]]["merchant_id"].values
    if len(ring_merchants) < 2:
        ring_merchants = merchants_df["merchant_id"].values[:10]

    rows = []
    per_type = n_fraud // len(FRAUD_TYPES)
    remainder = n_fraud - per_type * len(FRAUD_TYPES)
    counts = {ft: per_type for ft in FRAUD_TYPES}
    counts[FRAUD_TYPES[0]] += remainder

    txn_counter = 0

    for fraud_type, n in counts.items():
        difficulties = rng.choice(DIFFICULTY_LEVELS, size=n, p=DIFFICULTY_WEIGHTS)
        target_users = rng.choice(users_df["user_id"].values, size=n)
        offsets_days = rng.uniform(0, WINDOW_DAYS, size=n)
        timestamps = WINDOW_START + pd.to_timedelta(offsets_days, unit="D")

        for i in range(n):
            difficulty = difficulties[i]
            severity = _severity_for_difficulty(difficulty, rng)
            uid = target_users[i]

            row = _base_fraud_row(rng, merchants_indexed, merchants_df, uid, timestamps[i])
            row["difficulty"] = difficulty
            row["fraud_type"] = fraud_type
            row["is_fraud"] = 1
            row["is_trap_case"] = 0
            row["action_label"] = "auto_flag" if difficulty == "easy" else "escalate"

            if fraud_type == "velocity_abuse":
                row["user_txn_count_1h"] = float(rng.uniform(3, 3 + severity * 3))
                row["user_txn_count_24h"] = row["user_txn_count_1h"] + rng.uniform(2, 10)
                row["user_txn_sum_24h"] = row["amount"] * row["user_txn_count_24h"] * rng.uniform(0.6, 1.0)
                row["user_distinct_merchants_24h"] = rng.uniform(1, 3)

            elif fraud_type == "ring_collusion":
                row["merchant_id"] = rng.choice(ring_merchants)
                m = merchants_indexed.loc[row["merchant_id"]]
                row["merchant_category"] = m["merchant_category"]
                row["shared_device_count_network"] = int(rng.uniform(3, 3 + severity * 2))
                row["shared_ip_count_network"] = int(rng.uniform(2, 2 + severity * 2))
                row["shared_card_count_network"] = int(rng.uniform(1, 1 + severity))
                row["ring_cluster_score"] = min(1.0, 0.3 + severity * 0.08)
                row["device_linked_flagged_accounts"] = int(rng.uniform(1, severity))

            elif fraud_type == "category_mismatch":
                # amount inconsistent with the merchant's own declared category baseline.
                # severity is capped here (log-scale is exponential -- an uncapped
                # multiplier blows up to unrealistic billions within a few steps).
                m = merchants_indexed.loc[row["merchant_id"]]
                capped_severity = min(severity, 3.0)
                off_mu = m["amount_log_mu"] + capped_severity * 0.7
                raw_amount = float(rng.lognormal(mean=off_mu, sigma=m["amount_log_sigma"]))
                row["amount"] = min(raw_amount, 5_000_000.0)  # hard safety cap, INR
                row["category_mismatch_flag"] = True

            elif fraud_type == "geo_impossible":
                row["geo_distance_from_home_km"] = float(rng.uniform(500, 500 + severity * 800))
                row["geo_mismatch_flag"] = True
                row["ip_country_mismatch_flag"] = bool(rng.random() < 0.5 + severity * 0.05)
                row["device_change_flag"] = True

            elif fraud_type == "stolen_card_testing":
                row["amount"] = float(rng.uniform(1, 50) / severity)  # small "test" amounts
                row["is_first_time_pair"] = True
                row["user_distinct_merchants_24h"] = float(rng.uniform(3, 3 + severity * 3))
                row["device_change_flag"] = True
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


def _base_fraud_row(rng, merchants_indexed, merchants_df, uid, timestamp):
    mid = rng.choice(merchants_df["merchant_id"].values)
    m = merchants_indexed.loc[mid]
    amount = float(rng.lognormal(mean=m["amount_log_mu"], sigma=m["amount_log_sigma"]))

    return {
        "user_id": uid,
        "merchant_id": mid,
        "merchant_category": m["merchant_category"],
        "amount": round(amount, 2),
        "timestamp": timestamp,
        "hour_of_day": timestamp.hour,
        "day_of_week": timestamp.day_name(),
        "payment_method": rng.choice(PAYMENT_METHODS),
        "is_first_time_pair": bool(rng.random() < 0.6),
        "device_id_hash": f"D{rng.integers(0, 900000):06d}",
        "device_change_flag": False,
        "geo_distance_from_home_km": float(abs(rng.normal(2, 3))),
        "geo_mismatch_flag": False,
        "ip_country_mismatch_flag": False,
        "network_asn_risk_tier": "low",
        "category_mismatch_flag": False,
        "shared_device_count_network": int(rng.poisson(0.05)),
        "shared_ip_count_network": int(rng.poisson(0.05)),
        "shared_card_count_network": int(rng.poisson(0.03)),
        "ring_cluster_score": float(rng.beta(1, 40)),
        "device_linked_flagged_accounts": 0,
        "user_txn_count_1h": float(rng.poisson(0.5)),
        "user_txn_count_24h": float(rng.poisson(2)),
        "user_txn_count_7d": float(rng.poisson(6)),
        "user_txn_sum_24h": amount * rng.uniform(1, 2),
        "user_txn_sum_7d": amount * rng.uniform(2, 5),
        "user_distinct_merchants_24h": float(rng.poisson(1.5)),
        "merchant_txn_count_1h": float(rng.poisson(3)),
        "merchant_txn_count_24h": float(rng.poisson(20)),
        "amount_zscore_vs_user_baseline": float(rng.normal(0, 1)),
        "amount_vs_merchant_percentile": 5,
        "deviation_from_typical_hour": float(rng.uniform(0, 3)),
        "merchant_tenure_days": m["tenure_days"],
        "user_tenure_days": int(rng.integers(1, 2500)),
    }