"""
Generates legitimate transactions sampled from each entity's own profile,
then computes real rolling-window velocity features and entity-relative
deviation scores. This is what makes a large payment to a regular
high-ticket merchant (the "car dealer" case) genuinely look normal in the
data, rather than just being globally rare.
"""

import numpy as np
import pandas as pd

from .entities import PAYMENT_METHODS

WINDOW_START = pd.Timestamp("2026-05-01")
WINDOW_DAYS = 90


def _assign_regular_merchants(users_df, merchants_df, rng, k_regulars=4):
    """Each user gets a small pool of 'regular' merchants they transact with
    repeatedly, plus occasional one-off merchants. This is what creates a
    learnable is_first_time_pair signal and realistic repeat-purchase structure."""
    merchant_ids = merchants_df["merchant_id"].values
    regulars = {}
    for uid in users_df["user_id"]:
        regulars[uid] = rng.choice(merchant_ids, size=k_regulars, replace=False)
    return regulars


def generate_legitimate_transactions(merchants_df, users_df, n_target, seed=100):
    rng = np.random.default_rng(seed)
    merchants_indexed = merchants_df.set_index("merchant_id")
    regulars = _assign_regular_merchants(users_df, merchants_df, rng)

    rows = []
    txn_counter = 0

    # allocate roughly n_target transactions across users, weighted by each
    # user's own typical activity level
    weights = users_df["typical_monthly_txn_count"].values.astype(float)
    weights = weights / weights.sum()
    per_user_counts = rng.multinomial(n_target, weights)

    for (_, user), n_txns in zip(users_df.iterrows(), per_user_counts):
        if n_txns == 0:
            continue
        uid = user["user_id"]
        reg_merchants = regulars[uid]
        devices = user["device_ids"]

        # 85% of a user's transactions go to their regular merchants, 15% new
        is_new_merchant = rng.random(n_txns) < 0.15
        chosen_merchants = np.where(
            is_new_merchant,
            rng.choice(merchants_df["merchant_id"].values, size=n_txns),
            rng.choice(reg_merchants, size=n_txns),
        )

        # timestamps: poisson process over the window
        offsets_days = np.sort(rng.uniform(0, WINDOW_DAYS, size=n_txns))
        timestamps = WINDOW_START + pd.to_timedelta(offsets_days, unit="D")

        for i in range(n_txns):
            mid = chosen_merchants[i]
            m = merchants_indexed.loc[mid]
            amount = float(rng.lognormal(mean=m["amount_log_mu"], sigma=m["amount_log_sigma"]))
            device = rng.choice(devices)
            device_change = rng.random() < 0.05  # occasional legit new device

            rows.append({
                "transaction_id": f"T{txn_counter:08d}",
                "user_id": uid,
                "merchant_id": mid,
                "merchant_category": m["merchant_category"],
                "amount": round(amount, 2),
                "timestamp": timestamps[i],
                "payment_method": rng.choice(PAYMENT_METHODS, p=None),
                "is_first_time_pair": bool(is_new_merchant[i]),
                "device_id_hash": device,
                "device_change_flag": bool(device_change),
                "geo_distance_from_home_km": float(abs(rng.normal(2, 3))),  # mostly near home
                "geo_mismatch_flag": False,
                "ip_country_mismatch_flag": False,
                "network_asn_risk_tier": rng.choice(["low", "low", "low", "medium"]),
                "category_mismatch_flag": False,
                "shared_device_count_network": int(rng.poisson(0.05)),
                "shared_ip_count_network": int(rng.poisson(0.05)),
                "shared_card_count_network": int(rng.poisson(0.03)),
                "ring_cluster_score": float(rng.beta(1, 40)),
                "device_linked_flagged_accounts": 0,
                "is_fraud": 0,
                "fraud_type": "none",
            })
            txn_counter += 1

    df = pd.DataFrame(rows)
    df = _add_derived_features(df, merchants_df, users_df)
    return df


def _add_derived_features(df, merchants_df, users_df):
    merchants_indexed = merchants_df.set_index("merchant_id")
    users_indexed = users_df.set_index("user_id")

    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_name()

    # merchant-relative z-score, computed analytically from the merchant's
    # own lognormal parameters -- this is what makes "large payment to a
    # regularly-high-ticket merchant" score as normal.
    mu = df["merchant_id"].map(merchants_indexed["amount_log_mu"])
    sigma = df["merchant_id"].map(merchants_indexed["amount_log_sigma"])
    df["amount_zscore_vs_merchant_baseline"] = (np.log(df["amount"]) - mu) / sigma

    # percentile band (safe, bucketed version of the same signal)
    df["amount_vs_merchant_percentile"] = pd.qcut(
        df["amount_zscore_vs_merchant_baseline"], 10, labels=False, duplicates="drop"
    )

    df["merchant_tenure_days"] = df["merchant_id"].map(merchants_indexed["tenure_days"])
    df["user_tenure_days"] = df["user_id"].map(users_indexed["tenure_days"])

    # user-relative z-score: running mean/std of this user's own amounts up
    # to (and excluding) the current transaction
    df["_log_amount"] = np.log(df["amount"])
    grp = df.groupby("user_id")["_log_amount"]
    running_mean = grp.transform(lambda s: s.shift().expanding().mean())
    running_std = grp.transform(lambda s: s.shift().expanding().std())
    df["amount_zscore_vs_user_baseline"] = (
        (df["_log_amount"] - running_mean) / running_std.replace(0, np.nan)
    ).fillna(0)

    df["deviation_from_typical_hour"] = 0.0  # legit default; fraud injector overrides

    # rolling velocity features via time-indexed rolling per user
    df = df.set_index("timestamp")
    vel = (
        df.groupby("user_id")["amount"]
        .rolling("1h").count().rename("user_txn_count_1h")
    )
    df = df.join(vel.reset_index(level=0, drop=True))

    vel24 = df.groupby("user_id")["amount"].rolling("24h").count().rename("user_txn_count_24h")
    df = df.join(vel24.reset_index(level=0, drop=True))

    vel7d = df.groupby("user_id")["amount"].rolling("7D").count().rename("user_txn_count_7d")
    df = df.join(vel7d.reset_index(level=0, drop=True))

    sum24 = df.groupby("user_id")["amount"].rolling("24h").sum().rename("user_txn_sum_24h")
    df = df.join(sum24.reset_index(level=0, drop=True))

    sum7d = df.groupby("user_id")["amount"].rolling("7D").sum().rename("user_txn_sum_7d")
    df = df.join(sum7d.reset_index(level=0, drop=True))

    df["_merchant_code"] = df["merchant_id"].astype("category").cat.codes.astype(float)
    distinct24 = (
        df.groupby("user_id")["_merchant_code"]
        .rolling("24h").apply(lambda x: len(set(x)), raw=True)
        .rename("user_distinct_merchants_24h")
    )
    df = df.join(distinct24.reset_index(level=0, drop=True))
    df = df.drop(columns=["_merchant_code"])

    df = df.reset_index()

    # merchant-side rolling counts need the frame sorted by (merchant_id, timestamp)
    # instead of (user_id, timestamp), so compute on a separately-sorted copy and
    # merge back on transaction_id.
    merch_sorted = df.sort_values(["merchant_id", "timestamp"]).set_index("timestamp")
    mvel1h = (
        merch_sorted.groupby("merchant_id")["amount"].rolling("1h").count()
        .rename("merchant_txn_count_1h").reset_index(level=0, drop=True)
    )
    mvel24 = (
        merch_sorted.groupby("merchant_id")["amount"].rolling("24h").count()
        .rename("merchant_txn_count_24h").reset_index(level=0, drop=True)
    )
    merch_feats = pd.DataFrame({
        "transaction_id": merch_sorted["transaction_id"].values,
        "merchant_txn_count_1h": mvel1h.values,
        "merchant_txn_count_24h": mvel24.values,
    })
    df = df.merge(merch_feats, on="transaction_id", how="left")
    df = df.drop(columns=["_log_amount"])

    fill_cols = [
        "user_txn_count_1h", "user_txn_count_24h", "user_txn_count_7d",
        "user_txn_sum_24h", "user_txn_sum_7d", "user_distinct_merchants_24h",
        "merchant_txn_count_1h", "merchant_txn_count_24h",
    ]
    df[fill_cols] = df[fill_cols].fillna(0)

    # trap case tagging: high absolute amount (would trip a naive global
    # threshold) but low merchant-relative deviation (normal for THIS merchant)
    global_p90 = df["amount"].quantile(0.90)
    df["is_trap_case"] = (
        (df["amount"] > global_p90) & (df["amount_zscore_vs_merchant_baseline"].abs() < 1.0)
    ).astype(int)

    df["difficulty"] = "n/a"  # only meaningful for fraud rows
    df["action_label"] = "auto_clear"

    return df