"""
Trains the explanation head using a FastSHAP-style objective -- but as ONE
model rather than the paper's original two (a separate surrogate + a
separate explainer). The shared backbone doubles as its own surrogate: it's
already trained to output a sensible fraud probability even when features
are masked out (using the tokenizer's existing "missing" embeddings), so
every "coalition value" needed for the FastSHAP objective is just another
forward pass of the SAME model with different tokens hidden.

Adaptation, stated plainly: the original FastSHAP paper trains two
independent networks. Sharing one backbone across prediction + explanation
+ surrogate roles is our own extension for parameter efficiency and
architectural simplicity -- say it this way in the pitch, not as "this is
what the paper does."

Steps:
  1. Fine-tune the backbone with random feature masking so it tolerates
     missing features gracefully (this IS the surrogate).
  2. Train the explanation head: for each transaction, sample random
     feature subsets, get the (now mask-tolerant) model's prediction for
     each, and fit the explanation head to satisfy the weighted
     least-squares relationship that characterizes Shapley values.
  3. Enforce the efficiency axiom by construction: rescale the head's raw
     output so it always sums to exactly (prediction - baseline).
  4. Validate against the TreeSHAP oracle already computed.

Run:
    python -m src.explainability.train_explanation_head --config small --epochs 5
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer
from src.models.feature_list import N_FEATURE_TOKENS, NUMERIC_FEATURES, CATEGORICAL_FEATURES

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(PROCESSED_DIR, "checkpoints")

N_NUMERIC = len(NUMERIC_FEATURES)


def sample_keep_mask(batch_size, mask_prob, generator, device):
    """True = feature kept. mask_prob is the probability a feature gets
    HIDDEN, so lower mask_prob = more features kept."""
    return (torch.rand(batch_size, N_FEATURE_TOKENS, generator=generator).to(device) > mask_prob)


def finetune_as_surrogate(model, train_loader, device, epochs=2, lr=5e-5):
    """Step 1: teach the existing prediction head to stay sensible under
    random feature masking. This is what qualifies the shared backbone to
    act as its own FastSHAP surrogate -- without this, masked-out forward
    passes would just produce garbage, and the explanation head would be
    trained against noise."""
    print("Step 1/3: fine-tuning backbone to tolerate feature masking (becoming its own surrogate)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    bce_loss = nn.BCEWithLogitsLoss()
    rng_state = torch.Generator().manual_seed(0)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        n = 0
        for batch in train_loader:
            numeric = batch["numeric"].to(device)
            categorical = batch["categorical"].to(device)
            is_fraud = batch["is_fraud"].to(device)

            # vary the coalition size across the FULL range, not a fixed 50% --
            # Shapley values are defined by averaging contributions across every
            # coalition size, so only ever testing "half hidden" biases what
            # the surrogate learns to handle.
            mask_prob = float(torch.empty(1).uniform_(0.05, 0.95))
            keep_mask = sample_keep_mask(numeric.shape[0], mask_prob, rng_state, device)

            optimizer.zero_grad()
            out = model(numeric, categorical, keep_mask=keep_mask)
            loss = bce_loss(out["fraud_logit"], is_fraud)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(is_fraud)
            n += len(is_fraud)
        print(f"  surrogate fine-tune epoch {epoch+1}/{epochs}  loss={total_loss/n:.4f}")


def train_explanation_head(model, train_loader, device, epochs=5, lr=1e-4, n_coalitions=8,
                            unfreeze_last_n_layers=0):
    """Step 2: train the explanation head using a FastSHAP-style objective.
    For each transaction, sample several random coalitions, get the
    (mask-tolerant) model's prediction under each, and push the
    explanation head's output toward satisfying the same weighted
    least-squares characterization of Shapley values FastSHAP uses --
    without ever needing precomputed ground-truth Shapley labels.

    unfreeze_last_n_layers: if >0, also lets the LAST N transformer encoder
    layers adapt (small learning rate) alongside the explanation head. The
    default (0, everything but the head frozen) can leave per-feature token
    representations too undifferentiated for the head to extract real
    per-feature signal from -- if fidelity stays weak/near-uniform after
    more epochs, this is the next lever, not a full backbone unfreeze."""
    print("Step 2/3: training explanation head (FastSHAP-style objective, no ground-truth labels needed)...")
    if unfreeze_last_n_layers > 0:
        print(f"  also unfreezing last {unfreeze_last_n_layers} encoder layer(s) at reduced LR")

    # freeze everything except the explanation head (and optionally the last
    # N encoder layers) -- the backbone and prediction head are already
    # trained; only these parts adapt further here
    total_layers = len(model.encoder.layers)
    unfreeze_layer_idx = set(range(total_layers - unfreeze_last_n_layers, total_layers)) \
        if unfreeze_last_n_layers > 0 else set()

    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if "explanation_head" in name:
            param.requires_grad = True
            head_params.append(param)
        elif any(f"encoder.layers.{i}." in name for i in unfreeze_layer_idx):
            param.requires_grad = True
            backbone_params.append(param)
        else:
            param.requires_grad = False

    param_groups = [{"params": head_params, "lr": lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * 0.1})  # smaller LR -- don't disturb it too fast
    optimizer = torch.optim.AdamW(param_groups)
    rng_state = torch.Generator().manual_seed(1)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        n = 0
        for batch in train_loader:
            numeric = batch["numeric"].to(device)
            categorical = batch["categorical"].to(device)
            batch_size = numeric.shape[0]

            with torch.no_grad():
                full_out = model(numeric, categorical)
                full_pred = torch.sigmoid(full_out["fraud_logit"])
                baseline_keep = torch.zeros(batch_size, N_FEATURE_TOKENS, dtype=torch.bool, device=device)
                baseline_out = model(numeric, categorical, keep_mask=baseline_keep)
                baseline_pred = torch.sigmoid(baseline_out["fraud_logit"])

            explanation_out = model(numeric, categorical)
            attribution = explanation_out["attribution"]  # (B, F), raw head output

            # efficiency axiom by construction, but ADDITIVE not multiplicative --
            # dividing by a near-zero raw sum (very possible early in training,
            # when the head is still close to its random init) causes the scale
            # factor to explode. Distributing the correction equally across
            # features is numerically stable and still satisfies the constraint
            # exactly.
            raw_sum = attribution.sum(dim=1, keepdim=True)
            target_sum = (full_pred - baseline_pred).unsqueeze(1)
            correction = (target_sum - raw_sum) / N_FEATURE_TOKENS
            attribution_calibrated = attribution + correction

            # sample coalitions across a FULL range of sizes (5%-95% masked),
            # not a fixed 50% -- see sample_keep_mask/mask_prob comment above
            loss = 0.0
            for _ in range(n_coalitions):
                coalition_mask_prob = float(torch.empty(1).uniform_(0.05, 0.95))
                keep_mask = sample_keep_mask(batch_size, coalition_mask_prob, rng_state, device)
                with torch.no_grad():
                    coalition_out = model(numeric, categorical, keep_mask=keep_mask)
                    coalition_pred = torch.sigmoid(coalition_out["fraud_logit"])

                predicted_sum = (attribution_calibrated * keep_mask.float()).sum(dim=1)
                actual_diff = (coalition_pred - baseline_pred)
                loss = loss + ((predicted_sum - actual_diff) ** 2).mean()

            loss = loss / n_coalitions

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_size
            n += batch_size

        print(f"  explanation head epoch {epoch+1}/{epochs}  loss={total_loss/n:.6f}")

    # unfreeze everything again in case the checkpoint gets used for further training
    for param in model.parameters():
        param.requires_grad = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="small", choices=["small", "medium", "target"])
    parser.add_argument("--surrogate_epochs", type=int, default=2)
    parser.add_argument("--explanation_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_coalitions", type=int, default=8,
                         help="how many random coalitions sampled per batch for the "
                              "explanation-head objective -- more is more accurate but "
                              "roughly linearly slower")
    parser.add_argument("--unfreeze_last_n_layers", type=int, default=0,
                         help="also fine-tune the last N transformer encoder layers "
                              "(reduced LR) alongside the explanation head -- try 0 first "
                              "(cheaper), escalate to 1-2 if fidelity stays weak")
    parser.add_argument("--sample_n", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading datasets and existing trained checkpoint...")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=args.sample_n)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No trained checkpoint found at {ckpt_path}. "
            f"Run src/models/train.py --config {args.config} first -- the "
            f"explanation head trains on TOP of an already-trained prediction head."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model = FraudTransformer(ckpt["cat_vocab_sizes"], config_name=args.config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
          f"val_f1={ckpt.get('val_metrics', {}).get('f1', '?')}")

    finetune_as_surrogate(model, train_loader, device, epochs=args.surrogate_epochs)
    train_explanation_head(model, train_loader, device, epochs=args.explanation_epochs,
                            n_coalitions=args.n_coalitions,
                            unfreeze_last_n_layers=args.unfreeze_last_n_layers)

    out_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}_with_explainer.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config_name": args.config,
        "cat_vocab_sizes": preprocessor.vocab_sizes(),
    }, out_path)
    print(f"\nStep 3/3: saved model with trained explanation head: {out_path}")
    print("Next: run src/explainability/validate_explanation_fidelity.py to check "
          "this against the TreeSHAP oracle.")


if __name__ == "__main__":
    main()