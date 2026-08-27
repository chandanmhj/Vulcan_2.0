"""
Checks whether the explanation head's fast, single-forward-pass
attributions actually agree with the TreeSHAP oracle's exact values --
this is the real fidelity number for the pitch, not the training loss.

Two different models producing attributions in two different output spaces
(the transformer explains a sigmoid probability delta, XGBoost's TreeSHAP
explains log-odds/margin), so we compare via:
  1. Spearman rank correlation per transaction -- do the two methods agree
     on WHICH features matter most, even if the exact numbers differ in scale?
  2. Top-3 feature overlap -- of the 3 features each method calls most
     important for a transaction, how many match?

Run:
    python -m src.explainability.validate_explanation_fidelity --config small
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer
from src.models.feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="small", choices=["small", "medium", "target"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oracle_path = os.path.join(PROCESSED_DIR, "treeshap_oracle_values.npz")
    if not os.path.exists(oracle_path):
        raise FileNotFoundError(
            f"No TreeSHAP oracle values found at {oracle_path}. "
            f"Run src/explainability/treeshap_oracle.py first."
        )
    oracle = np.load(oracle_path, allow_pickle=True)
    oracle_shap = oracle["shap_values"]              # (n, n_features) -- log-odds space
    oracle_txn_ids = oracle["transaction_ids"]
    oracle_feature_names = list(oracle["feature_names"])

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}_with_explainer.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No trained explanation head found at {ckpt_path}. "
            f"Run src/explainability/train_explanation_head.py --config {args.config} first."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=args.config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print("Loading val set and matching rows against the TreeSHAP oracle sample...")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=None)
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), low_memory=False).reset_index(drop=True)

    # match the oracle's sampled transaction_ids back to their row positions
    # in val_df, so we compare the SAME transactions the oracle explained
    id_to_pos = {tid: i for i, tid in enumerate(val_df["transaction_id"].values)}
    matched_positions = [id_to_pos[tid] for tid in oracle_txn_ids if tid in id_to_pos]
    print(f"  matched {len(matched_positions)} / {len(oracle_txn_ids)} oracle transactions")

    numeric_matched = val_ds.numeric[matched_positions].to(device)
    categorical_matched = val_ds.categorical[matched_positions].to(device)
    oracle_matched = oracle_shap[[list(oracle_txn_ids).index(val_df.iloc[p]["transaction_id"])
                                   for p in matched_positions]]

    # feature-name column order must match between the transformer's
    # attribution output and the oracle's saved feature_names -- both are
    # built from NUMERIC_FEATURES + CATEGORICAL_FEATURES, so this should
    # already be consistent, but assert it rather than assume it
    assert oracle_feature_names == ALL_MODEL_FEATURES, (
        "Feature order mismatch between oracle and model -- check feature_list.py "
        "hasn't changed since the oracle was computed."
    )

    with torch.no_grad():
        out = model(numeric_matched, categorical_matched)
        model_attribution = out["attribution"].cpu().numpy()

    print(f"\n=== Fidelity check on {len(matched_positions)} transactions ===")

    # 1. per-transaction Spearman rank correlation: do the two methods agree
    # on the RELATIVE importance ordering of features, even in different scales?
    correlations = []
    for i in range(len(matched_positions)):
        corr, _ = spearmanr(model_attribution[i], oracle_matched[i])
        if not np.isnan(corr):
            correlations.append(corr)
    correlations = np.array(correlations)
    print(f"Mean Spearman rank correlation: {correlations.mean():.4f} "
          f"(std={correlations.std():.4f}, n={len(correlations)})")

    # 2. top-3 feature overlap
    overlaps = []
    for i in range(len(matched_positions)):
        model_top3 = set(np.argsort(-np.abs(model_attribution[i]))[:3])
        oracle_top3 = set(np.argsort(-np.abs(oracle_matched[i]))[:3])
        overlaps.append(len(model_top3 & oracle_top3) / 3.0)
    overlaps = np.array(overlaps)
    print(f"Mean top-3 feature overlap: {overlaps.mean():.4f} "
          f"(1.0 = perfect agreement; random-chance baseline for {len(ALL_MODEL_FEATURES)} "
          f"features is ~{3*3/len(ALL_MODEL_FEATURES)/3:.3f}, NOT 0.33 -- that figure only "
          f"holds for a 9-feature model, corrected here)")

    # 3. global feature importance comparison (sanity check, not the headline number)
    model_global_importance = np.abs(model_attribution).mean(axis=0)
    oracle_global_importance = np.abs(oracle_matched).mean(axis=0)
    global_corr, _ = spearmanr(model_global_importance, oracle_global_importance)
    print(f"Global feature-importance rank correlation: {global_corr:.4f}")

    print("\nTop 5 features by the transformer's explanation head:")
    top5_model = pd.Series(model_global_importance, index=ALL_MODEL_FEATURES).sort_values(ascending=False).head(5)
    print(top5_model)

    print("\nTop 5 features by the TreeSHAP oracle (ground truth):")
    top5_oracle = pd.Series(oracle_global_importance, index=ALL_MODEL_FEATURES).sort_values(ascending=False).head(5)
    print(top5_oracle)


if __name__ == "__main__":
    main()