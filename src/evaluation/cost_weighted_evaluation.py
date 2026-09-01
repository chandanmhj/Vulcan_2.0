"""
The actual "the bar" requirement from Track 02: honest metrics including
false-positive cost. Precision/recall alone doesn't answer "did this system
make Razorpay more or less money" -- this script does.

Cost model (explicit, stated up front, not hidden):
  - Missed fraud (false negative): cost = the transaction's own amount.
    Using the real amount rather than a flat number is more defensible --
    a missed ₹50 fraud and a missed ₹5,00,000 fraud are not equally bad.
  - Wrongly frozen legitimate transaction (false positive / auto_flag on
    a legit transaction): a flat "friction cost" (customer service time,
    churn risk, immediate business disruption) PLUS a small percentage of
    the transaction amount (larger blocked transactions cause more damage
    to the merchant relationship). Both constants are named and printed,
    not buried in code, so anyone reviewing this can dispute or adjust them.
  - Escalation (routed to human review, correct or not): a fixed analyst
    review cost -- cheaper than a wrong auto-flag, since the transaction
    isn't actually blocked, just queued for a human to look at.
  - Correct decisions: zero additional cost.

Compares the trained system against a NAIVE baseline (flag purely on
absolute transaction amount, no entity-relative context) -- this is what
makes the false-positive-cost story real rather than asserted: it's the
naive baseline that actually shows why context-aware scoring (the whole
"car dealer" premise this project started from) matters in ₹.

Run:
    python -m src.evaluation.cost_weighted_evaluation --config small
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer
from src.models.feature_list import ACTION_LABELS

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")

# ---- explicit, named cost assumptions -- change these and rerun if you
# disagree with them, but never leave them implicit ----
FALSE_POSITIVE_FRICTION_COST = 500.0       # ₹, flat: support time, churn risk
FALSE_POSITIVE_AMOUNT_PENALTY_PCT = 0.02   # ₹, +2% of the blocked transaction's amount
ESCALATION_REVIEW_COST = 75.0              # ₹, flat: analyst time to review


def compute_cost(true_fraud, action, amount):
    """action is one of ACTION_LABELS. Returns cost in ₹ for one transaction."""
    if true_fraud:
        if action == "auto_clear":
            return amount  # full loss -- fraud went through undetected
        elif action == "escalate":
            return ESCALATION_REVIEW_COST  # caught via human review
        else:  # auto_flag -- correctly blocked
            return 0.0
    else:
        if action == "auto_flag":
            return FALSE_POSITIVE_FRICTION_COST + FALSE_POSITIVE_AMOUNT_PENALTY_PCT * amount
        elif action == "escalate":
            return ESCALATION_REVIEW_COST  # minor friction, not a full block
        else:  # auto_clear -- correct
            return 0.0


def naive_baseline_action(amount, global_p95):
    """A naive system with no entity-relative context: flag purely on
    absolute amount. This is the strawman the whole project's premise (the
    car-dealer case) argues against -- computing its real ₹ cost is what
    makes that argument concrete instead of just plausible-sounding."""
    if amount > global_p95:
        return "auto_flag"
    return "auto_clear"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="small", choices=["small", "medium", "target"])
    parser.add_argument("--split", default="test", choices=["val", "test"],
                         help="test is the true held-out set -- use it for final reported numbers")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading datasets and trained model...")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=None)
    ds = test_ds if args.split == "test" else val_ds
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{args.split}.csv"), low_memory=False).reset_index(drop=True)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=args.config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"Running inference on {len(df)} {args.split} transactions...")
    with torch.no_grad():
        out = model(ds.numeric.to(device), ds.categorical.to(device))
        action_pred_idx = out["action_logits"].argmax(dim=-1).cpu().numpy()

    df["system_action"] = [ACTION_LABELS[i] for i in action_pred_idx]

    global_p95 = df["amount"].quantile(0.95)
    df["naive_action"] = df["amount"].apply(lambda a: naive_baseline_action(a, global_p95))

    df["system_cost"] = df.apply(
        lambda r: compute_cost(bool(r["is_fraud"]), r["system_action"], r["amount"]), axis=1
    )
    df["naive_cost"] = df.apply(
        lambda r: compute_cost(bool(r["is_fraud"]), r["naive_action"], r["amount"]), axis=1
    )

    print("\n" + "=" * 60)
    print("COST ASSUMPTIONS (stated explicitly -- adjust and rerun if you disagree)")
    print("=" * 60)
    print(f"  Missed fraud (false negative): full transaction amount lost")
    print(f"  Wrongly blocked legit transaction: ₹{FALSE_POSITIVE_FRICTION_COST:.0f} flat "
          f"+ {FALSE_POSITIVE_AMOUNT_PENALTY_PCT*100:.0f}% of transaction amount")
    print(f"  Escalated to human review: ₹{ESCALATION_REVIEW_COST:.0f} flat, regardless of outcome")

    print("\n" + "=" * 60)
    print(f"RESULTS on {args.split} set ({len(df)} transactions, "
          f"{df['is_fraud'].sum()} real fraud cases)")
    print("=" * 60)

    total_system_cost = df["system_cost"].sum()
    total_naive_cost = df["naive_cost"].sum()
    reduction = total_naive_cost - total_system_cost
    reduction_pct = 100 * reduction / total_naive_cost if total_naive_cost > 0 else 0

    print(f"\nTotal cost -- naive (amount-threshold) baseline: ₹{total_naive_cost:,.0f}")
    print(f"Total cost -- trained system:                    ₹{total_system_cost:,.0f}")
    print(f"Cost reduction:                                   ₹{reduction:,.0f} ({reduction_pct:.1f}%)")

    print("\n--- Breakdown: trap cases specifically (the actual product value) ---")
    trap = df[df["is_trap_case"] == 1]
    if len(trap) > 0:
        naive_trap_flagged = (trap["naive_action"] != "auto_clear").mean()
        system_trap_flagged = (trap["system_action"] != "auto_clear").mean()
        print(f"  n={len(trap)} legitimate-but-large transactions "
              f"(e.g. the 'regular car dealer' case)")
        print(f"  Naive baseline wrongly flags: {naive_trap_flagged*100:.1f}%")
        print(f"  Trained system wrongly flags:  {system_trap_flagged*100:.1f}%")
        print(f"  Naive baseline cost on trap cases alone: ₹{trap['naive_cost'].sum():,.0f}")
        print(f"  Trained system cost on trap cases alone: ₹{trap['system_cost'].sum():,.0f}")

    print("\n--- System action distribution ---")
    print(df["system_action"].value_counts())

    print("\n--- Cost by fraud difficulty (system, fraud rows only) ---")
    fraud_only = df[df["is_fraud"] == 1]
    print(fraud_only.groupby("difficulty")["system_cost"].agg(["sum", "mean", "count"]))


if __name__ == "__main__":
    main()