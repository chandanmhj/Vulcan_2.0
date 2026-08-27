"""
Single source of truth for which columns from the generated CSVs are actual
model inputs. Referenced by dataset.py, tokenizer.py, and train.py so the
feature list never drifts out of sync between them.

device_id_hash is deliberately excluded from model inputs -- it's a raw
identifier, not a generalizable signal. Including it would let the model
partially memorize specific devices instead of learning transferable fraud
patterns (the same class of shortcut-learning risk we've been designing
around since the entity-leakage discussion).
"""

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "user_txn_count_1h",
    "user_txn_count_24h",
    "user_txn_count_7d",
    "user_txn_sum_24h",
    "user_txn_sum_7d",
    "merchant_txn_count_1h",
    "merchant_txn_count_24h",
    "user_distinct_merchants_24h",
    "amount_zscore_vs_merchant_baseline",
    "amount_zscore_vs_user_baseline",
    "amount_vs_merchant_percentile",
    "merchant_tenure_days",
    "user_tenure_days",
    "deviation_from_typical_hour",
    "shared_device_count_network",
    "shared_ip_count_network",
    "shared_card_count_network",
    "ring_cluster_score",
    "device_linked_flagged_accounts",
    "geo_distance_from_home_km",
]

CATEGORICAL_FEATURES = [
    "day_of_week",
    "merchant_category",
    "payment_method",
    "currency",
    "is_first_time_pair",
    "category_mismatch_flag",
    "device_change_flag",
    "geo_mismatch_flag",
    "ip_country_mismatch_flag",
    "network_asn_risk_tier",
]

# total feature tokens (excluding the CLS token) -- this is also the
# dimensionality of the explanation head's output vector
N_FEATURE_TOKENS = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)

ACTION_LABELS = ["auto_clear", "auto_flag", "escalate"]