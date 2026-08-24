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
