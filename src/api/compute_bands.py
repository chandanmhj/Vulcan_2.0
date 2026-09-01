"""
Computes qualitative band thresholds (25th/50th/75th/95th percentile) for
every SAFE numeric feature, from real training data. Even a "safe" feature
gets shown to a merchant as a band ("higher than usual"), never a raw
number -- an exact figure can still leak information about where a
detection threshold sits. Restricted features never reach this step at all.

Run once after data generation, before the API layer is used:
    python -m src.api.compute_bands
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.api.sensitivity_taxonomy import NUMERIC_SENSITIVITY

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
OUT_PATH = os.path.join(os.path.dirname(__file__), "band_thresholds.json")


def main():
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"), low_memory=False)

    bands = {}
    safe_numeric = [f for f, tag in NUMERIC_SENSITIVITY.items() if tag == "safe"]

    for feature in safe_numeric:
        vals = train_df[feature].astype(float).dropna()
        bands[feature] = {
            "p25": float(np.percentile(vals, 25)),
            "p50": float(np.percentile(vals, 50)),
            "p75": float(np.percentile(vals, 75)),
            "p95": float(np.percentile(vals, 95)),
        }

    with open(OUT_PATH, "w") as f:
        json.dump(bands, f, indent=2)

    print(f"Computed bands for {len(bands)} safe numeric features -> {OUT_PATH}")
    for feature, b in bands.items():
        print(f"  {feature}: p25={b['p25']:.2f} p50={b['p50']:.2f} p75={b['p75']:.2f} p95={b['p95']:.2f}")


if __name__ == "__main__":
    main()