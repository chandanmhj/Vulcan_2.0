"""
Trains an XGBoost model on the same feature set as the transformer, and
computes EXACT Shapley values for it via TreeSHAP. This is the oracle: the
ground truth the transformer's explanation head gets validated against
(how close is the fast, single-forward-pass attribution to what TreeSHAP,
run properly, actually says?).

Deliberately NOT the production explainer -- TreeSHAP is exact but too slow
to run per-transaction at scale, which is the entire reason the FastSHAP-
style explanation head exists. This oracle exists purely to validate that
head's fidelity, and to serve as a baseline model for the cost-weighted
evaluation later (naive-model comparison).

Uses XGBoost's native categorical support (enable_categorical=True) rather
than the transformer's integer-encoded categoricals -- ordinal label
encoding would falsely imply an ordering between categories like
"electronics" and "jewelry" that a tree split could exploit spuriously.

Run:
    python -m src.explainability.treeshap_oracle
"""

import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _prepare_xgb_frame(df):
    """XGBoost's categorical support wants pandas 'category' dtype columns,
    not integer-encoded ones -- this is a different prep path from the
    transformer's Preprocessor on purpose (see module docstring)."""
    X = df[ALL_MODEL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str).astype("category")
    for col in NUMERIC_FEATURES:
        X[col] = X[col].astype(float)
    return X


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("Loading train/val...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"), low_memory=False)
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), low_memory=False)

    X_train = _prepare_xgb_frame(train_df)
    y_train = train_df["is_fraud"].astype(int)
    X_val = _prepare_xgb_frame(val_df)
    y_val = val_df["is_fraud"].astype(int)

    print(f"Training XGBoost oracle on {len(X_train)} rows, {len(ALL_MODEL_FEATURES)} features...")
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    probs = model.predict_proba(X_val)[:, 1]
    preds = (probs > 0.5).astype(int)
    print("\n=== Oracle (XGBoost) validation metrics ===")
    print(f"  precision: {precision_score(y_val, preds):.4f}")
    print(f"  recall:    {recall_score(y_val, preds):.4f}")
    print(f"  f1:        {f1_score(y_val, preds):.4f}")
    print(f"  roc_auc:   {roc_auc_score(y_val, probs):.4f}")

    model_path = os.path.join(CHECKPOINT_DIR, "xgboost_oracle.json")
    model.save_model(model_path)
    print(f"\nSaved oracle model: {model_path}")

    # ---- TreeSHAP: exact Shapley values, fast because it's tree-based ----
    print("\nComputing TreeSHAP values on a validation sample (this is the exact,")
    print("ground-truth explanation the transformer's fast head gets checked against)...")

    sample_n = min(5000, len(X_val))
    sample_idx = np.random.default_rng(0).choice(len(X_val), size=sample_n, replace=False)
    X_sample = X_val.iloc[sample_idx].reset_index(drop=True)

    # NOTE: shap.TreeExplainer has a known incompatibility with newer XGBoost
    # JSON model dumps (base_score written as a bracketed string, which shap's
    # parser rejects). Using XGBoost's own native SHAP computation instead --
    # same exact TreeSHAP algorithm, no external-library parsing involved.
    dmatrix = xgb.DMatrix(X_sample, enable_categorical=True)
    contribs = model.get_booster().predict(dmatrix, pred_contribs=True)  # (n, n_features+1)
    shap_values = contribs[:, :-1]
    base_value = contribs[:, -1]

    # sanity check: efficiency axiom -- shap values + base value should
    # reconstruct the model's actual output (in log-odds space for XGBoost)
    reconstructed = base_value + shap_values.sum(axis=1)
    raw_margin = model.predict(X_sample, output_margin=True)
    max_diff = np.max(np.abs(reconstructed - raw_margin))
    print(f"Efficiency-axiom check (should be ~0): max diff = {max_diff:.6f}")

    out_path = os.path.join(PROCESSED_DIR, "treeshap_oracle_values.npz")
    np.savez(
        out_path,
        shap_values=shap_values,
        base_value=base_value,
        sample_idx=sample_idx,
        feature_names=np.array(ALL_MODEL_FEATURES),
        transaction_ids=val_df.iloc[sample_idx]["transaction_id"].values,
    )
    print(f"Saved TreeSHAP reference values: {out_path}")

    print("\nTop 10 features by mean |SHAP value| (global importance):")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=ALL_MODEL_FEATURES).sort_values(ascending=False)
    print(importance.head(10))


if __name__ == "__main__":
    main()