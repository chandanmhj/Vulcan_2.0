"""
Main entry point: generates the full synthetic dataset end-to-end.

Order (matches the locked plan -- do not reorder):
  1. entities (merchants, users) -- shared ground truth
  2. legitimate transactions, sampled from each entity's own baseline
  3. fraud transactions, injected as graded deviations from the SAME entities
  4. unstructured text fields
  5. split by entity_id (never by row) into train/val/test
  6. save raw + processed + a generation summary report

Run:
    python -m src.data_generation.generate_dataset
"""

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_generation.entities import generate_merchants, generate_users
from src.data_generation.transactions import generate_legitimate_transactions
from src.data_generation.fraud_injection import generate_fraud_transactions
from src.data_generation.text_generation import generate_text_fields

# ---- scale config: as large as is comfortably generatable in one run ----
N_MERCHANTS = 3000
N_USERS = 15000
N_LEGIT_TXNS = 180000
FRAUD_RATE = 0.10  # 10% fraud in the FULL generated set (oversampled vs. real-world
                    # base rates on purpose, for learnability -- documented, not hidden)
N_FRAUD_TXNS = int(N_LEGIT_TXNS * FRAUD_RATE / (1 - FRAUD_RATE))

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

ALL_COLUMNS = [
    "transaction_id", "user_id", "merchant_id",
    "amount", "timestamp", "hour_of_day", "day_of_week",
    "merchant_category", "payment_method", "currency", "is_first_time_pair",
    "user_txn_count_1h", "user_txn_count_24h", "user_txn_count_7d",
    "user_txn_sum_24h", "user_txn_sum_7d",
    "merchant_txn_count_1h", "merchant_txn_count_24h",
    "user_distinct_merchants_24h",
    "amount_zscore_vs_merchant_baseline", "amount_zscore_vs_user_baseline",
    "amount_vs_merchant_percentile", "category_mismatch_flag",
    "merchant_tenure_days", "user_tenure_days", "deviation_from_typical_hour",
    "shared_device_count_network", "shared_ip_count_network",
    "shared_card_count_network", "ring_cluster_score",
    "device_linked_flagged_accounts",
    "device_id_hash", "device_change_flag", "geo_distance_from_home_km",
    "geo_mismatch_flag", "ip_country_mismatch_flag", "network_asn_risk_tier",
    "merchant_business_description", "order_item_description",
    "merchant_category_declared_vs_observed_note",
    "is_fraud", "fraud_type", "difficulty", "is_trap_case", "action_label",
]


def main():
    t0 = time.time()
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print(f"[1/6] Generating {N_MERCHANTS} merchants and {N_USERS} users...")
    merchants_df = generate_merchants(N_MERCHANTS)
    users_df = generate_users(N_USERS)
    merchants_df.to_csv(os.path.join(RAW_DIR, "merchants.csv"), index=False)
    users_df.drop(columns=["device_ids"]).to_csv(os.path.join(RAW_DIR, "users.csv"), index=False)

    print(f"[2/6] Generating {N_LEGIT_TXNS} legitimate transactions "
          f"(this includes real rolling-window velocity computation, may take a bit)...")
    legit_df = generate_legitimate_transactions(merchants_df, users_df, N_LEGIT_TXNS)
    print(f"      -> generated {len(legit_df)} legitimate transactions "
          f"({legit_df['is_trap_case'].sum()} tagged as trap cases)")

    print(f"[3/6] Generating {N_FRAUD_TXNS} fraud transactions across "
          f"{5} fraud typologies with graded difficulty...")
    fraud_df = generate_fraud_transactions(merchants_df, users_df, legit_df, N_FRAUD_TXNS)
    print(f"      -> generated {len(fraud_df)} fraud transactions")
    print(fraud_df.groupby(["fraud_type", "difficulty"]).size())

    print("[4/6] Adding unstructured text fields...")
    full_df = pd.concat([legit_df, fraud_df], ignore_index=True, sort=False)
    full_df["currency"] = "INR"
    full_df = generate_text_fields(full_df, merchants_df)

    # make sure every declared column exists even if a path didn't set it
    for col in ALL_COLUMNS:
        if col not in full_df.columns:
            full_df[col] = np.nan
    full_df = full_df[ALL_COLUMNS]

    raw_path = os.path.join(RAW_DIR, "transactions_full.csv")
    full_df.to_csv(raw_path, index=False)
    print(f"      -> saved full dataset: {raw_path} ({len(full_df)} rows)")

    print("[5/6] Splitting by ENTITY ID (user_id) — not by row — into train/val/test...")
    rng = np.random.default_rng(999)
    unique_users = np.array(full_df["user_id"].unique(), dtype=object)
    perm = rng.permutation(len(unique_users))
    unique_users = unique_users[perm]
    n = len(unique_users)
    train_users = set(unique_users[: int(n * 0.70)])
    val_users = set(unique_users[int(n * 0.70): int(n * 0.85)])
    test_users = set(unique_users[int(n * 0.85):])

    train_df = full_df[full_df["user_id"].isin(train_users)]
    val_df = full_df[full_df["user_id"].isin(val_users)]
    test_df = full_df[full_df["user_id"].isin(test_users)]

    assert set(train_df["user_id"]).isdisjoint(set(val_df["user_id"]))
    assert set(train_df["user_id"]).isdisjoint(set(test_df["user_id"]))
    assert set(val_df["user_id"]).isdisjoint(set(test_df["user_id"]))

    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)

    print(f"      -> train: {len(train_df)} rows ({train_df['is_fraud'].mean():.2%} fraud)")
    print(f"      -> val:   {len(val_df)} rows ({val_df['is_fraud'].mean():.2%} fraud)")
    print(f"      -> test:  {len(test_df)} rows ({test_df['is_fraud'].mean():.2%} fraud)")
    print(f"      -> zero user_id overlap confirmed across all three splits")

    print("[6/6] Writing generation summary...")
    summary_path = os.path.join(RAW_DIR, "generation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("SYNTHETIC DATASET GENERATION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Merchants generated:        {len(merchants_df)}\n")
        f.write(f"Users generated:            {len(users_df)}\n")
        f.write(f"Legitimate transactions:    {len(legit_df)}\n")
        f.write(f"  of which trap cases:      {int(legit_df['is_trap_case'].sum())}\n")
        f.write(f"Fraud transactions:         {len(fraud_df)}\n")
        f.write(f"Total transactions:         {len(full_df)}\n")
        f.write(f"Overall fraud rate:         {full_df['is_fraud'].mean():.2%}\n\n")
        f.write("Fraud breakdown by type and difficulty:\n")
        f.write(str(fraud_df.groupby(["fraud_type", "difficulty"]).size()) + "\n\n")
        f.write("Split sizes (by entity/user_id, zero overlap):\n")
        f.write(f"  train: {len(train_df)} rows, {len(train_users)} users\n")
        f.write(f"  val:   {len(val_df)} rows, {len(val_users)} users\n")
        f.write(f"  test:  {len(test_df)} rows, {len(test_users)} users\n\n")
        f.write(f"Generation time: {time.time() - t0:.1f}s\n")

    print(f"\nDone in {time.time() - t0:.1f}s. Summary written to {summary_path}")


if __name__ == "__main__":
    main()