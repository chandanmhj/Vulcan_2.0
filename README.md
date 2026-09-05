# Fraud Risk Explainability Engine

**Razorpay AI Buildathon — Track 02: AI Risk Manager**

A calibrated, evidence-grounded fraud triage system designed to reduce **false-positive merchant freezes** while preserving fraud detection performance. For every flagged transaction, it produces an **audience-aware explanation**: sanitized evidence for merchants and full evidence for reviewers.

---

## 1. Problem

Payment risk models can identify suspicious transactions without clearly explaining **why** a transaction was flagged or proving that the explanation is grounded in the evidence used by the model.

Vulcan addresses this with five layers:

1. **Transformer risk model** — prediction, explanation, and action heads.
2. **TreeSHAP oracle** — reference explanations used to measure explanation fidelity.
3. **Sensitivity-aware evidence masking** — restricted information is removed **before** explanation generation.
4. **LLM explanation layer** — generates grounded explanations separately for each audience.
5. **Cost-weighted evaluation** — measures business impact using false positives, false negatives, and review costs rather than accuracy alone.

---

## 2. System Flow

```text
Transaction
    │
    ▼
Feature Tokenization
    │
    ▼
Transformer Risk Model
    ├── Fraud Risk
    ├── Explanation Signals
    └── Recommended Action
    │
    ▼
Evidence Selection
    │
    ▼
Sensitivity / Privacy Masking
    │
    ├───────────────┐
    ▼               ▼
Merchant View    Reviewer View
(sanitized)      (full detail)
    │               │
    └───────┬───────┘
            ▼
      Grounded LLM Explanation
            │
            ▼
     Action + Explanation
```

---

## 3. Dataset

The generated dataset contains:

| Metric | Value |
|---|---:|
| Total transactions | **200,000** |
| Legitimate transactions | **180,000** |
| Fraudulent transactions | **20,000** |
| Merchants | **3,000** |
| Users | **15,000** |
| Fraud typologies | **5** |
| Legitimate trap cases | **10,631** |
| Train transactions | **140,453** |
| Validation transactions | **29,756** |
| Test transactions | **29,791** |
| User ID overlap across splits | **0** |

The train/validation/test split is performed by **`user_id` rather than individual rows**, preventing the same user from appearing in multiple splits.

### Fraud Typologies

- `category_mismatch`
- `geo_impossible`
- `ring_collusion`
- `stolen_card_testing`
- `velocity_abuse`

Each typology is generated with **easy, medium, and hard** difficulty levels.

---

## 4. Model

The system was evaluated across three Transformer sizes:

| Model | Parameters | Precision | Recall | F1 | Action Accuracy |
|---|---:|---:|---:|---:|---:|
| Small | **206,469** | **99.64%** | **94.59%** | **97.05%** | **97.50%** |
| Medium | **1,202,693** | **99.82%** | **95.50%** | **97.62%** | **97.69%** |
| Target | **6,344,197** | **99.72%** | **96.55%** | **98.11%** | **97.40%** |

The **Target Transformer** provides the strongest overall fraud-detection performance, with **98.11% F1** and **96.55% recall**.

### Target Model Confusion Matrix

| Metric | Count |
|---|---:|
| True Positives | **2,856** |
| False Positives | **8** |
| False Negatives | **102** |
| True Negatives | **26,790** |

---

## 5. Explainability Validation

A separate **XGBoost + TreeSHAP** model acts as the explanation oracle.

### TreeSHAP Oracle

| Metric | Value |
|---|---:|
| Precision | **99.89%** |
| Recall | **95.67%** |
| F1 | **97.74%** |
| ROC-AUC | **99.90%** |
| Transactions explained with TreeSHAP | **5,000** |
| Maximum efficiency-axiom difference | **0.000010** |

### Transformer Explanation Head

| Metric | Value |
|---|---:|
| Mean Spearman correlation | **0.3689** |
| Standard deviation | **0.1553** |
| Mean top-3 feature overlap | **0.1115** |
| Random-chance baseline (32 features) | **~0.094** |
| Global feature-rank correlation | **-0.4331** |

The transaction-level results show **some correspondence with the TreeSHAP oracle**, but the negative global rank correlation shows that the explanation head's global feature ordering is not yet aligned with TreeSHAP. This is an important limitation rather than a metric to hide.

---

## 6. Business / Cost Evaluation

The system is evaluated against a simple **amount-threshold baseline**.

### Cost Assumptions

| Event | Cost |
|---|---:|
| Missed fraud (false negative) | **Full transaction amount** |
| Wrongly blocked legitimate transaction | **₹500 + 2% of transaction amount** |
| Human review escalation | **₹75** |

The test set contains **29,791 transactions**, including **3,078 real fraud cases**.

### Best Recorded Test Result

| Metric | Amount |
|---|---:|
| Naive baseline cost | **₹51,940,314** |
| Trained system cost | **₹4,362,414** |
| Cost reduction | **₹47,577,899** |
| Relative cost reduction | **91.6%** |

### Trap-Case Performance

Trap cases are legitimate, high-value transactions that can look suspicious to a simple amount-based rule.

| Metric | Naive Baseline | Trained System |
|---|---:|---:|
| Legitimate trap cases | **1,583** | **1,583** |
| Wrongly flagged | **56.9%** | **0.0%** |
| Cost on trap cases | **₹6,628,949** | **₹0** |

This is the key product outcome: the model avoids freezing legitimate high-value merchants while maintaining strong fraud detection.

### System Action Distribution

| Action | Count |
|---|---:|
| Auto-clear | **26,850** |
| Escalate | **1,604** |
| Auto-flag | **1,337** |

---

## 7. Cost by Fraud Difficulty

On the final recorded test evaluation, system cost for fraud transactions was:

| Difficulty | Cost | Mean Cost | Cases |
|---|---:|---:|---:|
| Easy | **₹1,992,392** | **₹1,652.07** | **1,206** |
| Medium | **₹1,276,091** | **₹1,019.24** | **1,252** |
| Hard | **₹1,093,856** | **₹1,764.28** | **620** |

---

## 8. Why the Architecture Matters

The system is deliberately separated into **decision, evidence, and generation** stages:

- The **risk model** decides whether a transaction is suspicious and what action is appropriate.
- The **explanation head** identifies evidence associated with the decision.
- **TreeSHAP** provides an independent reference for explanation fidelity.
- The **masking layer** enforces sensitivity boundaries before any LLM generation.
- The **LLM** converts only the permitted evidence into an audience-specific explanation.

This prevents the LLM from becoming the source of truth for the fraud decision and reduces the risk of explanations containing unsupported or sensitive information.

---

## 9. Repository Structure

The repository is organized into separate layers for data generation, modeling, explainability, evaluation, and API-level explanation control.

```text
fraud-explainability-engine/
|
+-- data/
|   +-- raw/                  # Generated entities and transaction batches
|   +-- processed/            # Training / validation / test data
|   `-- schemas/              # Feature schema and sensitivity taxonomy
|
+-- src/
|   +-- data_generation/     # Entity, transaction and fraud generation
|   +-- models/              # Tokenizer, Transformer, task heads, training
|   +-- explainability/      # TreeSHAP oracle and fidelity evaluation
|   +-- evaluation/          # Cost metrics, ablations and sanitization tests
|   `-- api/                 # Masking and audience-aware LLM pipeline
|
+-- configs/                 # Model and cost-function configuration
+-- notebooks/               # Analysis and experiments
+-- tests/                   # Unit and sanitization tests
`-- docs/                    # Architecture, pitch and supporting material
```

> **Why this structure?** Each layer has a clear responsibility: generate realistic fraud scenarios, train the risk model, validate explanations independently, enforce evidence-sensitivity rules, and measure business impact.

## 10. Current Results at a Glance

| Area | Result |
|---|---:|
| Dataset | **200,000 transactions** |
| Fraud typologies | **5** |
| Target model | **6.34M parameters** |
| Target F1 | **98.11%** |
| Target recall | **96.55%** |
| Target precision | **99.72%** |
| TreeSHAP oracle ROC-AUC | **99.90%** |
| Explanation Spearman correlation | **0.3689** |
| Test-set cost reduction | **91.6%** |
| Trap-case false-positive rate | **0.0%** |
| User overlap between splits | **0** |

