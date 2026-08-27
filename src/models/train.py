"""
Trains the prediction head (fraud probability) and action head (triage
decision) jointly against the shared backbone.

The explanation head exists in the architecture (see architecture.py) and
runs in every forward pass, but its real training objective needs the
TreeSHAP oracle -- see src/explainability/ (next file to build). Training
it against nothing here would just teach it noise, so we deliberately
leave it untrained in this script rather than faking a loss for it.

Run:
    python -m src.models.train --config small --epochs 3 --sample_n 20000
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.dataset import load_datasets
from src.models.architecture import FraudTransformer

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "checkpoints")


def evaluate(model, loader, device):
    model.eval()
    total, correct_action = 0, 0
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for batch in loader:
            numeric = batch["numeric"].to(device)
            categorical = batch["categorical"].to(device)
            is_fraud = batch["is_fraud"].to(device)
            action_label = batch["action_label"].to(device)

            out = model(numeric, categorical)
            pred = (torch.sigmoid(out["fraud_logit"]) > 0.5).float()

            tp += ((pred == 1) & (is_fraud == 1)).sum().item()
            fp += ((pred == 1) & (is_fraud == 0)).sum().item()
            fn += ((pred == 0) & (is_fraud == 1)).sum().item()
            tn += ((pred == 0) & (is_fraud == 0)).sum().item()

            action_pred = out["action_logits"].argmax(dim=-1)
            correct_action += (action_pred == action_label).sum().item()
            total += len(is_fraud)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    action_acc = correct_action / total if total > 0 else 0.0

    return {
        "precision": precision, "recall": recall, "f1": f1,
        "action_accuracy": action_acc,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="small", choices=["small", "medium", "target"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sample_n", type=int, default=None,
                         help="subsample train set for a fast smoke test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading datasets...")
    train_ds, val_ds, test_ds, preprocessor = load_datasets(PROCESSED_DIR, sample_n=args.sample_n)
    print(f"  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    preprocessor.save(os.path.join(CHECKPOINT_DIR, "preprocessor.json"))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = FraudTransformer(preprocessor.vocab_sizes(), config_name=args.config).to(device)
    print(f"Model config: {args.config}  |  parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        for batch in train_loader:
            numeric = batch["numeric"].to(device)
            categorical = batch["categorical"].to(device)
            is_fraud = batch["is_fraud"].to(device)
            action_label = batch["action_label"].to(device)

            optimizer.zero_grad()
            out = model(numeric, categorical)

            loss_pred = bce_loss(out["fraud_logit"], is_fraud)
            loss_action = ce_loss(out["action_logits"], action_label)
            loss = loss_pred + loss_action

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(is_fraud)

        train_loss = running_loss / len(train_ds)
        metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  "
              f"val_precision={metrics['precision']:.3f}  val_recall={metrics['recall']:.3f}  "
              f"val_f1={metrics['f1']:.3f}  val_action_acc={metrics['action_accuracy']:.3f}  "
              f"({time.time() - t0:.1f}s)")

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{args.config}.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config_name": args.config,
        "cat_vocab_sizes": preprocessor.vocab_sizes(),
    }, ckpt_path)
    print(f"\nSaved checkpoint: {ckpt_path}")

    print("\nFinal validation metrics:")
    final_metrics = evaluate(model, val_loader, device)
    for k, v in final_metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()