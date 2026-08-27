"""
Loads a trained checkpoint and breaks down performance by difficulty level
and trap-case handling -- the numbers that actually matter for the pitch,
beyond the single aggregate precision/recall figure.

Run from the project root:
    python -m src.evaluation.check_difficulty_breakdown --config small
"""

import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="small", choices=["small", "medium", "target"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading full datasets (this matches what the model was trained/validated on)...")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=None)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=ckpt["config_name"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), low_memory=False).reset_index(drop=True)

    with torch.no_grad():
        out = model(val_ds.numeric.to(device), val_ds.categorical.to(device))
        probs = torch.sigmoid(out["fraud_logit"]).cpu().numpy()
        preds = (probs > 0.5).astype(int)

    val_df["pred"] = preds
    val_df["prob"] = probs
    val_df["correct"] = (val_df["pred"] == val_df["is_fraud"]).astype(int)

    print("\n=== Recall by difficulty (fraud rows only) ===")
    fraud_only = val_df[val_df.is_fraud == 1]
    print(fraud_only.groupby("difficulty")["correct"].agg(["mean", "count"]))

    print("\n=== Recall by fraud_type + difficulty (hard cases only) ===")
    hard = fraud_only[fraud_only.difficulty == "hard"]
    print(hard.groupby("fraud_type")["correct"].agg(["mean", "count"]))

    print("\n=== False positive rate on trap cases (the actual product value) ===")
    trap = val_df[val_df.is_trap_case == 1]
    print(f"n={len(trap)}  FP rate={(trap['pred']==1).mean():.4f}")

    print("\n=== False positive rate on ordinary legit transactions ===")
    ordinary = val_df[(val_df.is_fraud == 0) & (val_df.is_trap_case == 0)]
    print(f"n={len(ordinary)}  FP rate={(ordinary['pred']==1).mean():.4f}")

    print("\n=== Mean predicted probability by difficulty ===")
    print(fraud_only.groupby("difficulty")["prob"].mean())


if __name__ == "__main__":
    main()