"""
Generates the ablation study chart -- the empirical justification for why
this architecture size was chosen, not a guessed parameter count copied
from a blog post's estimate of Vulcan's scale.

Results below are hardcoded from your actual GPU training run (A100 MIG
slice, full 140K-row training set, 8 epochs each) and the cost-weighted
evaluation on the held-out test set. If you retrain, update these numbers
to match -- don't let this drift from what you actually measured.

Run:
    python -m src.evaluation.generate_ablation_chart
"""

import os

import matplotlib.pyplot as plt

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "docs")

# --- real results from your GPU training run ---
RESULTS = {
    "small":  {"params": 206_469,   "precision": 0.9964, "recall": 0.9459, "f1": 0.9705, "cost_reduction_pct": 75.0},
    "medium": {"params": 1_202_693, "precision": 0.9982, "recall": 0.9550, "f1": 0.9762, "cost_reduction_pct": 89.3},
    "target": {"params": 6_344_197, "precision": 0.9972, "recall": 0.9655, "f1": 0.9811, "cost_reduction_pct": 91.6},
}
XGBOOST_ORACLE = {"precision": 0.9989, "recall": 0.9567, "f1": 0.9774}


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)

    sizes = list(RESULTS.keys())
    params = [RESULTS[s]["params"] for s in sizes]
    recall = [RESULTS[s]["recall"] for s in sizes]
    f1 = [RESULTS[s]["f1"] for s in sizes]
    cost_reduction = [RESULTS[s]["cost_reduction_pct"] for s in sizes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- left: params vs recall/F1, with XGBoost oracle as a reference line ---
    ax1.plot(params, recall, marker="o", linewidth=2, label="Transformer recall", color="#2563eb")
    ax1.plot(params, f1, marker="s", linewidth=2, label="Transformer F1", color="#7c3aed")
    ax1.axhline(y=XGBOOST_ORACLE["recall"], color="#dc2626", linestyle="--", linewidth=1.5,
                label=f"XGBoost oracle recall ({XGBOOST_ORACLE['recall']:.3f})")
    ax1.set_xscale("log")
    ax1.set_xlabel("Parameters (log scale)")
    ax1.set_ylabel("Score")
    ax1.set_title("Model size vs. detection performance")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.3)
    for i, s in enumerate(sizes):
        ax1.annotate(s, (params[i], recall[i]), textcoords="offset points", xytext=(0, -18), fontsize=9, ha="center")

    # --- right: params vs cost reduction vs naive baseline ---
    ax2.plot(params, cost_reduction, marker="o", linewidth=2, color="#059669")
    ax2.set_xscale("log")
    ax2.set_xlabel("Parameters (log scale)")
    ax2.set_ylabel("Cost reduction vs. naive baseline (%)")
    ax2.set_title("Model size vs. real ₹ cost reduction\n(false-positive + false-negative cost, test set)")
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 100)
    for i, s in enumerate(sizes):
        ax2.annotate(f"{s}\n{cost_reduction[i]:.1f}%", (params[i], cost_reduction[i]),
                     textcoords="offset points", xytext=(0, 10), fontsize=9, ha="center")

    plt.tight_layout()
    out_path = os.path.join(DOCS_DIR, "ablation_chart.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")

    # --- printed narrative, for pasting into the writeup ---
    print("\n--- Narrative summary ---")
    print(f"Small ({params[0]:,} params) -> Target ({params[2]:,} params): "
          f"{(params[2]/params[0]):.1f}x more parameters")
    print(f"Recall improvement: {recall[0]:.4f} -> {recall[2]:.4f} "
          f"({(recall[2]-recall[0])*100:.2f} percentage points)")
    print(f"Cost reduction improvement: {cost_reduction[0]:.1f}% -> {cost_reduction[2]:.1f}% "
          f"({cost_reduction[2]-cost_reduction[0]:.1f} percentage point gain)")
    print(f"All three sizes stay very close to the XGBoost oracle's recall "
          f"({XGBOOST_ORACLE['recall']:.4f}) -- small and medium sit slightly "
          f"below it, target ({recall[2]:.4f}) actually edges past it. On raw "
          f"tabular detection this is a near-tie with tree ensembles (consistent "
          f"with the literature that trees are hard to beat on flat feature "
          f"tables) -- the transformer's real value-add here is the explanation "
          f"head and audit trail XGBoost alone doesn't provide, not a claim of "
          f"outright detection supremacy.")
    print(f"Returns from scaling are real but not dramatic (target only ~31x "
          f"larger than small, for a ~2pp recall gain) -- this is the empirical "
          f"basis for NOT following a guessed Vulcan-scale parameter count "
          f"(24 layers, 100M+ params), which would be unjustified overfitting "
          f"risk on a 140K-row synthetic dataset.")


if __name__ == "__main__":
    main()