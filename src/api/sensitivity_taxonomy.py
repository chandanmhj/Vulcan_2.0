"""
The safe/restricted tag for every feature, in the SAME order as the
model's attribution vector (NUMERIC_FEATURES + CATEGORICAL_FEATURES from
feature_list.py) -- this ordering match is load-bearing, not cosmetic:
attribution[i] must correspond to SENSITIVITY_TAGS[i] for the masking
layer to filter the right things.

"safe" -- eligible for the merchant-facing explanation, always BANDED
(qualitative tier) rather than shown as a raw number, even when safe --
exact figures can still leak information about detection thresholds.

"restricted" -- evaluator/internal only. Never enters a user-facing
prompt, in any form (not raw, not banded, not mentioned by name).

This must be kept in sync with data/schemas/feature_schema.md by hand if
that file changes -- there's no automatic link between the two.
"""

from src.models.feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES

NUMERIC_SENSITIVITY = {
    "amount": "safe",
    "hour_of_day": "safe",
    "user_txn_count_1h": "safe",
    "user_txn_count_24h": "safe",
    "user_txn_count_7d": "safe",
    "user_txn_sum_24h": "safe",
    "user_txn_sum_7d": "safe",
    "merchant_txn_count_1h": "restricted",
    "merchant_txn_count_24h": "restricted",
    "user_distinct_merchants_24h": "safe",
    "amount_zscore_vs_merchant_baseline": "restricted",
    "amount_zscore_vs_user_baseline": "restricted",
    "amount_vs_merchant_percentile": "safe",
    "merchant_tenure_days": "safe",
    "user_tenure_days": "safe",
    "deviation_from_typical_hour": "restricted",
    "shared_device_count_network": "restricted",
    "shared_ip_count_network": "restricted",
    "shared_card_count_network": "restricted",
    "ring_cluster_score": "restricted",
    "device_linked_flagged_accounts": "restricted",
    "geo_distance_from_home_km": "restricted",
}

CATEGORICAL_SENSITIVITY = {
    "day_of_week": "safe",
    "merchant_category": "safe",
    "payment_method": "safe",
    "currency": "safe",
    "is_first_time_pair": "safe",
    "category_mismatch_flag": "safe",
    "device_change_flag": "safe",
    "geo_mismatch_flag": "safe",
    "ip_country_mismatch_flag": "safe",
    "network_asn_risk_tier": "restricted",
}

# assert every feature in feature_list.py has a tag here -- fail loudly at
# import time if the two files drift out of sync, rather than silently
# leaking an untagged feature later
_missing = (set(NUMERIC_FEATURES) - set(NUMERIC_SENSITIVITY)) | \
           (set(CATEGORICAL_FEATURES) - set(CATEGORICAL_SENSITIVITY))
if _missing:
    raise RuntimeError(
        f"Feature(s) {_missing} exist in feature_list.py but have no sensitivity "
        f"tag here -- every feature MUST be explicitly tagged safe or restricted "
        f"before this module is safe to use."
    )

# ordered list matching the attribution vector's column order exactly
SENSITIVITY_TAGS = (
    [NUMERIC_SENSITIVITY[f] for f in NUMERIC_FEATURES] +
    [CATEGORICAL_SENSITIVITY[f] for f in CATEGORICAL_FEATURES]
)
ALL_FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# human-readable labels for building explanation text -- deliberately vague
# for anything that could hint at exact detection logic even when safe
DISPLAY_LABELS = {
    "amount": "transaction amount",
    "hour_of_day": "time of transaction",
    "user_txn_count_1h": "recent transaction frequency (last hour)",
    "user_txn_count_24h": "recent transaction frequency (last day)",
    "user_txn_count_7d": "recent transaction frequency (last week)",
    "user_txn_sum_24h": "total spending (last day)",
    "user_txn_sum_7d": "total spending (last week)",
    "user_distinct_merchants_24h": "number of different merchants used recently",
    "amount_vs_merchant_percentile": "amount relative to this merchant's typical range",
    "merchant_tenure_days": "how long this merchant has been active",
    "user_tenure_days": "how long this account has been active",
    "day_of_week": "day of the week",
    "merchant_category": "merchant category",
    "payment_method": "payment method used",
    "currency": "currency",
    "is_first_time_pair": "first transaction with this merchant",
    "category_mismatch_flag": "consistency with merchant's declared category",
    "device_change_flag": "device consistency",
    "geo_mismatch_flag": "location consistency",
    "ip_country_mismatch_flag": "network location consistency",
}