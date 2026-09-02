"""
FastAPI backend for the demo web app. Loads the real trained model once at
startup, and exposes two endpoints:

  GET /api/transactions      -> a sample of real val-set transactions to pick from
  GET /api/explain/{txn_id}  -> full pipeline for one transaction: fraud
                                 probability, decision, both evidence packages,
                                 and both LLM-generated explanations

Run:
    uvicorn src.api.server:app --reload --port 8000
"""

import os
import sys

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer
from src.models.feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ACTION_LABELS
from src.api.evidence_builder import build_evidence_package
from src.api.llm_explainer import generate_explanation

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")

app = FastAPI(title="Fraud Risk Explainability Engine")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_state = {}


@app.on_event("startup")
def load_everything():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=None)
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), low_memory=False).reset_index(drop=True)

    ckpt_path = os.path.join(CHECKPOINT_DIR, "model_small_with_explainer.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=ckpt.get("config_name", "small")).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _state["device"] = device
    _state["model"] = model
    _state["val_ds"] = val_ds
    _state["val_df"] = val_df
    print(f"Loaded model and {len(val_df)} transactions. Ready.")


@app.get("/api/transactions")
def list_transactions(limit: int = 30):
    """A mix of fraud, legit, and trap cases -- so the demo can show off
    the actual product value (correctly clearing a trap case), not just
    an arbitrary sample."""
    df = _state["val_df"]
    fraud_sample = df[df.is_fraud == 1].sample(min(10, (df.is_fraud == 1).sum()), random_state=1)
    trap_sample = df[df.is_trap_case == 1].sample(min(10, (df.is_trap_case == 1).sum()), random_state=1)
    legit_sample = df[(df.is_fraud == 0) & (df.is_trap_case == 0)].sample(min(10, len(df)), random_state=1)

    combined = pd.concat([fraud_sample, trap_sample, legit_sample]).drop_duplicates(subset="transaction_id")
    combined = combined.head(limit)

    return [
        {
            "transaction_id": row["transaction_id"],
            "amount": float(row["amount"]),
            "merchant_category": row["merchant_category"],
            "is_fraud": bool(row["is_fraud"]),
            "is_trap_case": bool(row["is_trap_case"]),
            "fraud_type": row["fraud_type"],
        }
        for _, row in combined.iterrows()
    ]


@app.get("/api/explain/{transaction_id}")
def explain_transaction(transaction_id: str):
    df = _state["val_df"]
    matches = df.index[df["transaction_id"] == transaction_id].tolist()
    if not matches:
        raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
    idx = matches[0]
    row = df.iloc[idx]

    val_ds = _state["val_ds"]
    model = _state["model"]
    device = _state["device"]

    with torch.no_grad():
        out = model(
            val_ds.numeric[idx:idx+1].to(device),
            val_ds.categorical[idx:idx+1].to(device),
        )
        fraud_prob = torch.sigmoid(out["fraud_logit"])[0].item()
        action_idx = out["action_logits"][0].argmax().item()
        attribution = out["attribution"][0].cpu().numpy()

    decision = ACTION_LABELS[action_idx]
    raw_values = {f: row[f] for f in NUMERIC_FEATURES + CATEGORICAL_FEATURES}

    user_evidence = build_evidence_package(attribution, raw_values, audience="user")
    evaluator_evidence = build_evidence_package(attribution, raw_values, audience="evaluator")

    try:
        user_explanation = generate_explanation(user_evidence, "user", decision)
        evaluator_explanation = generate_explanation(evaluator_evidence, "evaluator", decision)
    except Exception as e:
        user_explanation = f"[LLM call failed: {e}]"
        evaluator_explanation = f"[LLM call failed: {e}]"

    return {
        "transaction_id": transaction_id,
        "amount": float(row["amount"]),
        "merchant_category": row["merchant_category"],
        "payment_method": row["payment_method"],
        "hour_of_day": int(row["hour_of_day"]),
        "fraud_probability": fraud_prob,
        "decision": decision,
        "ground_truth_is_fraud": bool(row["is_fraud"]),
        "is_trap_case": bool(row["is_trap_case"]),
        "user_evidence": user_evidence,
        "evaluator_evidence": evaluator_evidence,
        "user_explanation": user_explanation,
        "evaluator_explanation": evaluator_explanation,
    }