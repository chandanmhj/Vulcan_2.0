# Fraud Risk Explainability Engine

A calibrated, evidence-grounded triage layer for payment fraud decisions: reduces
false-positive merchant freezes without increasing fraud loss, and produces an
audience-aware explanation (sanitized for merchants, full detail for reviewers)
for every flagged transaction.

Built for the Razorpay AI Buildathon — Track 02 (AI Risk Manager).

## Why this exists

Payment risk models (score-based or transformer-based) can flag a transaction
as fraud without explaining *why* in a way a merchant can act on, and without
proof the explanation is actually grounded in what the model saw. This project
builds:

1. A right-sized set-transformer risk model (prediction + explanation + action heads)
2. A TreeSHAP oracle used to validate the explanation head's fidelity
3. A sensitivity-tagged evidence masking layer (filters BEFORE generation, not after)
4. An LLM explanation layer that must cite grounded evidence, called once per audience
5. An evaluation harness reporting cost-weighted false-positive/false-negative numbers,
   not just accuracy

## Folder structure

```
fraud-explainability-engine/
├── data/
│   ├── raw/            # Generated entity pools + raw transaction batches (pre-processing)
│   ├── processed/       # Cleaned/tokenized data ready for model training (train/val/test splits)
│   └── schemas/         # Feature schema table, sensitivity taxonomy (safe/restricted tags)
├── src/
│   ├── data_generation/ # Entity generator, transaction generator, fraud-typology injectors
│   ├── models/           # Feature tokenizer, transformer backbone, 3 task heads, training loop
│   ├── explainability/   # TreeSHAP oracle, FastSHAP-style training objective, fidelity checks
│   ├── evaluation/        # Cost-weighted metrics, ablation study runner, sanitization test suite
│   └── api/               # Masking/redaction layer, LLM prompt templates, audience-aware calls
├── configs/               # Model size configs (small/medium/target), cost-function constants
├── notebooks/             # Exploration, ablation plots, sanity checks
├── tests/                 # Unit tests — especially sanitization guarantee tests
└── docs/                  # Architecture diagram, write-up, pitch notes
```

## Build order (matches the two-week plan)

1. `data/schemas/` — finalize feature list + sensitivity tags (BLOCKING — everything depends on this)
2. `src/data_generation/` — entity pool → legitimate transactions → graded fraud injections → split by entity
3. `src/models/` — tokenizer + backbone + 3 heads, small-model ablation first
4. `src/explainability/` — TreeSHAP oracle, explanation head training, fidelity metric
5. `src/api/` — masking layer + LLM explanation calls (sanitized vs full)
6. `src/evaluation/` — baseline vs. system comparison, cost-weighted numbers, sanitization tests
7. `docs/` — architecture diagram, pitch video script, Objectives/Challenges write-up

## Status

- [ ] Feature schema table
- [ ] Entity + transaction generator
- [ ] Model architecture (small/medium/target configs)
- [ ] TreeSHAP oracle + explanation head training
- [ ] Masking layer + LLM explanation pipeline
- [ ] Evaluation harness + ablation study
- [ ] Docs / pitch materials


(venv) PS C:\Users\drdee\projects\vulcan> python -m src.data_generation.generate_dataset
[1/6] Generating 3000 merchants and 15000 users...
[2/6] Generating 180000 legitimate transactions (this includes real rolling-window velocity computation, may take a bit)...
      -> generated 180000 legitimate transactions (10631 tagged as trap cases)
[3/6] Generating 20000 fraud transactions across 5 fraud typologies with graded difficulty...
      -> generated 20000 fraud transactions
fraud_type           difficulty
category_mismatch    easy          1591
                     hard           774
                     medium        1635
geo_impossible       easy          1592
                     hard           800
                     medium        1608
ring_collusion       easy          1619
                     hard           780
                     medium        1601
stolen_card_testing  easy          1658
                     hard           775
                     medium        1567
velocity_abuse       easy          1613
                     hard           761
                     medium        1626
dtype: int64
[4/6] Adding unstructured text fields...
      -> saved full dataset: C:\Users\drdee\projects\vulcan\src\data_generation\..\..\data\raw\transactions_full.csv (200000 rows)
[5/6] Splitting by ENTITY ID (user_id) — not by row — into train/val/test...
      -> train: 140295 rows (9.94% fraud)
      -> val:   30134 rows (10.19% fraud)
      -> test:  29571 rows (10.10% fraud)
      -> zero user_id overlap confirmed across all three splits
[6/6] Writing generation summary...

Done in 43.7s. Summary written to C:\Users\drdee\projects\vulcan\src\data_generation\..\..\data\raw\generation_summary.txt

Model config: target  |  parameters: 6,351,908
Epoch 1/8  train_loss=0.1877  val_precision=0.987  val_recall=0.941  val_f1=0.963  val_action_acc=0.972  (3813.8s)
Epoch 2/8  train_loss=0.1009  val_precision=0.977  val_recall=0.949  val_f1=0.963  val_action_acc=0.974  (5734.7s)
Epoch 3/8  train_loss=0.0904  val_precision=0.994  val_recall=0.962  val_f1=0.977  val_action_acc=0.975  (9562.3s)
Epoch 4/8  train_loss=0.0863  val_precision=0.993  val_recall=0.959  val_f1=0.976  val_action_acc=0.976  (3055.8s)
Epoch 5/8  train_loss=0.0807  val_precision=0.998  val_recall=0.952  val_f1=0.974  val_action_acc=0.976  (2717.5s)
Epoch 6/8  train_loss=0.0786  val_precision=0.997  val_recall=0.960  val_f1=0.978  val_action_acc=0.977  (2721.0s)
Epoch 7/8  train_loss=0.0756  val_precision=0.999  val_recall=0.948  val_f1=0.973  val_action_acc=0.976  (42953.8s)
Epoch 8/8  train_loss=0.0749  val_precision=0.998  val_recall=0.961  val_f1=0.980  val_action_acc=0.977  (10217.4s)

Saved checkpoint: C:\Users\drdee\projects\vulcan\src\models\..\..\data\processed\checkpoints\model_target.pt

Final validation metrics:
  precision: 0.9982449982449982
  recall: 0.9614604462474645
  f1: 0.9795074909591871
  action_accuracy: 0.9771810727248286
  tp: 2844
  fp: 5
  fn: 114
  tn: 26793
(venv) PS C:\Users\drdee\projects\vulcan> git sttus
git: 'sttus' is not a git command. See 'git --help'.

The most similar command is
        status
(venv) PS C:\Users\drdee\projects\vulcan> git status  
On branch master
nothing to commit, working tree clean
(venv) PS C:\Users\drdee\projects\vulcan> 



Model Performance

Vulcan was evaluated on a held-out validation set of 29,756 transactions, with the data split by user_id to prevent user overlap between training, validation, and test sets. The Small Transformer (206,469 parameters) achieved 99.64% precision, 94.59% recall, 97.05% F1 score, and 97.50% action accuracy. The Medium Transformer (1,202,693 parameters) improved to 99.82% precision, 95.50% recall, 97.62% F1 score, and 97.69% action accuracy. The Target Transformer (6,344,197 parameters) achieved the best overall fraud-detection performance, reaching 99.72% precision, 96.55% recall, 98.11% F1 score, and 97.40% action accuracy.

The Target model produced 2,856 true positives, 8 false positives, 102 false negatives, and 26,790 true negatives, demonstrating a particularly strong balance between precision and fraud detection recall.

Explainability Performance

For explainability, an XGBoost model was trained as the TreeSHAP oracle, achieving 99.89% precision, 95.67% recall, 97.74% F1 score, and 99.90% ROC-AUC on the validation set. TreeSHAP values were computed for 5,000 validation transactions, with an efficiency-axiom maximum difference of only 0.000010.

The learned Transformer explanation head achieved a mean Spearman rank correlation of 0.3689 with the TreeSHAP reference explanations, with a standard deviation of 0.1553. Its mean top-3 feature overlap was 0.1115, compared with the reported random-chance baseline of approximately 0.094 for 32 features. The global feature-importance rank correlation was -0.4331, indicating that while the explanation head learned some correspondence with the oracle at the transaction level, its global feature ranking did not closely match the TreeSHAP ranking.

Dataset

The dataset contains 200,000 transactions, consisting of 180,000 legitimate and 20,000 fraudulent transactions across five fraud typologies. The data was split by user_id, with 140,453 training transactions, 29,756 validation transactions, and 29,791 test transactions, and zero user_id overlap between the three splits.


Running inference on 29791 test transactions...

============================================================
COST ASSUMPTIONS (stated explicitly -- adjust and rerun if you disagree)
============================================================
  Missed fraud (false negative): full transaction amount lost
  Wrongly blocked legit transaction: ₹500 flat + 2% of transaction amount
  Escalated to human review: ₹75 flat, regardless of outcome

============================================================
RESULTS on test set (29791 transactions, 3078 real fraud cases)
============================================================

Total cost -- naive (amount-threshold) baseline: ₹51,940,314
Total cost -- trained system:                    ₹12,967,248
Cost reduction:                                   ₹38,973,066 (75.0%)

--- Breakdown: trap cases specifically (the actual product value) ---
  n=1583 legitimate-but-large transactions (e.g. the 'regular car dealer' case)
  Naive baseline wrongly flags: 56.9%
  Trained system wrongly flags:  0.0%
  Naive baseline cost on trap cases alone: ₹6,628,949
  Trained system cost on trap cases alone: ₹0

--- System action distribution ---
system_action
auto_clear    26903
escalate       1919
auto_flag       969
Name: count, dtype: int64

--- Cost by fraud difficulty (system, fraud rows only) ---
                     sum         mean  count
difficulty                                  
easy        5.287984e+06  4384.729783   1206
hard        5.552816e+06  8956.154319    620
medium      2.126223e+06  1698.261025   1252
Loading datasets and trained model...
Running inference on 29791 test transactions...

============================================================
COST ASSUMPTIONS (stated explicitly -- adjust and rerun if you disagree)
============================================================
  Missed fraud (false negative): full transaction amount lost
  Wrongly blocked legit transaction: ₹500 flat + 2% of transaction amount
  Escalated to human review: ₹75 flat, regardless of outcome

============================================================
RESULTS on test set (29791 transactions, 3078 real fraud cases)
============================================================

Total cost -- naive (amount-threshold) baseline: ₹51,940,314
Total cost -- trained system:                    ₹5,544,595
Cost reduction:                                   ₹46,395,718 (89.3%)

--- Breakdown: trap cases specifically (the actual product value) ---
  n=1583 legitimate-but-large transactions (e.g. the 'regular car dealer' case)
  Naive baseline wrongly flags: 56.9%
  Trained system wrongly flags:  0.0%
  Naive baseline cost on trap cases alone: ₹6,628,949
  Trained system cost on trap cases alone: ₹0

--- System action distribution ---
system_action
auto_clear    26838
escalate       1862
auto_flag      1091
Name: count, dtype: int64

--- Cost by fraud difficulty (system, fraud rows only) ---
                     sum         mean  count
difficulty                                  
easy        2.516178e+06  2086.383071   1206
hard        2.330484e+06  3758.845934    620
medium      6.969258e+05   556.649975   1252
Loading datasets and trained model...
Running inference on 29791 test transactions...

============================================================
COST ASSUMPTIONS (stated explicitly -- adjust and rerun if you disagree)
============================================================
  Missed fraud (false negative): full transaction amount lost
  Wrongly blocked legit transaction: ₹500 flat + 2% of transaction amount
  Escalated to human review: ₹75 flat, regardless of outcome

============================================================
RESULTS on test set (29791 transactions, 3078 real fraud cases)
============================================================

Total cost -- naive (amount-threshold) baseline: ₹51,940,314
Total cost -- trained system:                    ₹4,362,414
Cost reduction:                                   ₹47,577,899 (91.6%)

--- Breakdown: trap cases specifically (the actual product value) ---
  n=1583 legitimate-but-large transactions (e.g. the 'regular car dealer' case)
  Naive baseline wrongly flags: 56.9%
  Trained system wrongly flags:  0.0%
  Naive baseline cost on trap cases alone: ₹6,628,949
  Trained system cost on trap cases alone: ₹0

--- System action distribution ---
system_action
auto_clear    26850
escalate       1604
auto_flag      1337
Name: count, dtype: int64

--- Cost by fraud difficulty (system, fraud rows only) ---
                     sum         mean  count
difficulty                                  
easy        1.992392e+06  1652.066374   1206
hard        1.093856e+06  1764.284148    620
medium      1.276091e+06  1019.242041   1252