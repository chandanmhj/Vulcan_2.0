"""
Generates the persistent entity pool (merchants + users) that all transactions
are sampled from. This is the shared ground truth every downstream generator
references, so legitimate transactions, fraud injections, and "trap" cases all
stay consistent with a real entity's own behavioral baseline.
"""

import numpy as np
from faker import Faker

fake = Faker()

MERCHANT_CATEGORIES = [
    "electronics", "grocery", "automobile_dealer", "fashion_apparel",
    "restaurant", "travel_agency", "home_furnishing", "jewelry",
    "pharmacy", "education", "software_saas", "fitness_wellness",
    "hardware_tools", "gaming_digital_goods", "financial_services",
]

# category -> (lognormal mean of log-amount, lognormal sigma) in INR
# high-ticket categories (automobile, jewelry, financial services) get much
# higher baselines on purpose -- this is what makes the "car dealer" trap
# case representable in the data.
CATEGORY_AMOUNT_PARAMS = {
    "electronics": (8.5, 0.6),
    "grocery": (6.0, 0.5),
    "automobile_dealer": (12.5, 0.8),
    "fashion_apparel": (7.0, 0.6),
    "restaurant": (6.2, 0.4),
    "travel_agency": (9.5, 0.7),
    "home_furnishing": (8.0, 0.6),
    "jewelry": (10.5, 0.9),
    "pharmacy": (6.5, 0.5),
    "education": (9.0, 0.6),
    "software_saas": (8.2, 0.5),
    "fitness_wellness": (7.2, 0.4),
    "hardware_tools": (8.3, 0.6),
    "gaming_digital_goods": (6.8, 0.7),
    "financial_services": (10.0, 0.8),
}

PAYMENT_METHODS = ["upi", "credit_card", "debit_card", "netbanking", "wallet"]


def generate_merchants(n_merchants: int, seed: int = 42) -> "pd.DataFrame":
    import pandas as pd

    rng = np.random.default_rng(seed)
    fake.seed_instance(seed)

    rows = []
    for i in range(n_merchants):
        category = rng.choice(MERCHANT_CATEGORIES)
        mu, sigma = CATEGORY_AMOUNT_PARAMS[category]
        tenure_days = int(rng.integers(1, 2000))
        # small fraction of merchants are seeded as part of a collusion ring
        is_ring_member = rng.random() < 0.015

        rows.append({
            "merchant_id": f"M{i:06d}",
            "merchant_name": fake.company(),
            "merchant_category": category,
            "amount_log_mu": mu + rng.normal(0, 0.15),   # per-merchant jitter around category norm
            "amount_log_sigma": max(0.2, sigma + rng.normal(0, 0.05)),
            "tenure_days": tenure_days,
            "typical_daily_txn_count": max(1, int(rng.gamma(2.0, 8.0))),
            "is_ring_member": is_ring_member,
            "business_description": fake.catch_phrase() + " — " + category.replace("_", " "),
        })

    return pd.DataFrame(rows)


def generate_users(n_users: int, seed: int = 43) -> "pd.DataFrame":
    import pandas as pd

    rng = np.random.default_rng(seed)
    fake.seed_instance(seed)

    rows = []
    for i in range(n_users):
        home_lat = rng.uniform(8.0, 28.0)   # rough India lat range
        home_lon = rng.uniform(72.0, 88.0)  # rough India lon range
        tenure_days = int(rng.integers(1, 2500))
        n_devices = max(1, int(rng.poisson(1.2)))

        rows.append({
            "user_id": f"U{i:06d}",
            "home_lat": home_lat,
            "home_lon": home_lon,
            "tenure_days": tenure_days,
            "typical_monthly_txn_count": max(1, int(rng.gamma(3.0, 4.0))),
            "primary_payment_method": rng.choice(PAYMENT_METHODS),
            "device_ids": [f"D{rng.integers(0, 900000):06d}" for _ in range(n_devices)],
        })

    return pd.DataFrame(rows)