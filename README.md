<h1 align="center">Vulcan</h1>

Explore a payment fraud model’s decisions with transaction evidence, risk scores and explanations.

<p align="center">
  <strong>Fraud Risk Explainability Engine</strong><br>
  Razorpay AI Buildathon · Open Track
</p>

<p align="center">
  Vulcan flags suspicious payments and explains each decision to merchants and reviewers using the evidence each can see.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Transformer-4F46E5" alt="Transformer">
  <img src="https://img.shields.io/badge/XGBoost-006C67" alt="XGBoost">
  <img src="https://img.shields.io/badge/TreeSHAP-B83280" alt="TreeSHAP">
  <img src="https://img.shields.io/badge/LLM_Explanations-265D97" alt="LLM explanations">
</p>

<!-- Add a side-by-side example of the two explanations here.
<p align="center"><img src="./docs/demo.png" alt="Merchant and reviewer explanations for the same transaction" width="800"></p>
-->

> [!NOTE]
> All results come from generated transactions. The cost figures use the assumptions listed below and do not represent savings measured on live payments.

## Contents

- [About](#about)
- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Dataset](#dataset)
- [Model performance](#model-performance)
- [Explanation quality](#explanation-quality)
- [Cost evaluation](#cost-evaluation)
- [Project structure](#project-structure)

## About

A large payment can look suspicious even when it comes from a legitimate customer. Blocking it can disrupt a merchant’s business. Vulcan aims to reduce unnecessary freezes while catching fraud and giving reviewers enough evidence to investigate.

For each transaction, Vulcan recommends one of three actions — **auto-clear**, **escalate for review**, or **auto-flag**. For flagged payments, it produces two explanations.

| Audience | What they receive |
| :--- | :--- |
| Merchant | An explanation based on evidence cleared for disclosure |
| Reviewer | A detailed explanation with the full set of selected evidence |

## Results at a glance

| Measure | Result |
| :--- | ---: |
| Target Transformer F1 | **98.11%** |
| Target Transformer recall | **96.55%** |
| Reduction in estimated test costs versus an amount threshold | **91.6%** |
| Legitimate high-value test cases wrongly flagged | **0 of 1,583** |
| Mean transaction-level rank correlation with TreeSHAP | **0.3689** |

The strongest result was on legitimate high-value payments. A simple amount threshold flagged **56.9%** of those cases. Vulcan flagged **none**. Explanation quality remains an open issue, particularly when comparing feature importance across the dataset.

## How it works

1. **Score the payment.** A tokenizer converts transaction features into inputs for a Transformer. Three output heads estimate fraud risk, identify relevant features, and recommend an action.
2. **Select evidence.** The system uses the explanation signals to select evidence for the flagged payment.
3. **Apply disclosure rules.** The masking layer removes restricted evidence from the merchant view before the language model receives it. The reviewer view retains the full selected evidence.
4. **Write the explanations.** The language model generates a separate explanation for each audience. The risk model determines the recommended action.

During evaluation, the team compares the Transformer’s feature rankings with an independent TreeSHAP reference and estimates the cost of each action.

## Tech stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| Risk model | Transformer | Predicts fraud risk, ranks evidence, and recommends an action |
| Reference model | XGBoost | Provides a separate fraud classifier for comparison |
| Feature attribution | TreeSHAP | Measures how features contribute to XGBoost predictions |
| Privacy controls | Feature sensitivity rules | Filter evidence before generation |
| Explanation generation | Large language model (LLM) | Turns permitted evidence into a readable explanation |

## Dataset

The generated dataset contains **200,000 transactions** from **15,000 users** across **3,000 merchants**.

| Transaction type | Count |
| :--- | ---: |
| Legitimate | 180,000 |
| Fraudulent | 20,000 |
| High-value trap cases included in the legitimate group | 10,631 |

The generator creates easy, medium, and hard examples of five fraud patterns.

- `category_mismatch`
- `geo_impossible`
- `ring_collusion`
- `stolen_card_testing`
- `velocity_abuse`

### Data splits

Each `user_id` belongs to a single split. **No users appear in more than one split.**

| Split | Transactions |
| :--- | ---: |
| Training | 140,453 |
| Validation | 29,756 |
| Test | 29,791 |

## Model performance

The Target Transformer achieved the highest F1 and recall. The Medium model had the highest precision and action accuracy.

| Transformer | Parameters | Precision | Recall | F1 | Action accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Small | 206,469 | 99.64% | 94.59% | 97.05% | 97.50% |
| Medium | 1,202,693 | **99.82%** | 95.50% | 97.62% | **97.69%** |
| Target | 6,344,197 | 99.72% | **96.55%** | **98.11%** | 97.40% |

### Target model confusion matrix

| Actual outcome | Predicted fraud | Predicted legitimate |
| :--- | ---: | ---: |
| Fraud | 2,856 | 102 |
| Legitimate | 8 | 26,790 |

These counts total 29,756 transactions, matching the validation split size. The cost evaluation below covers 29,791 test transactions.

## Explanation quality

Vulcan uses TreeSHAP explanations from a separate XGBoost classifier as a reference. The comparison measures how closely the two models rank the same features. Agreement alone cannot establish which features drove the Transformer’s decision.

### Reference model

| Metric | Result |
| :--- | ---: |
| Precision | 99.89% |
| Recall | 95.67% |
| F1 | 97.74% |
| ROC-AUC | 99.90% |
| Transactions explained with TreeSHAP | 5,000 |
| Maximum TreeSHAP efficiency-axiom difference | 0.000010 |

### Transformer explanation head

| Metric | Result |
| :--- | ---: |
| Mean Spearman correlation per transaction | 0.3689 |
| Standard deviation | 0.1553 |
| Mean overlap among the top three features | 0.1115 |
| Expected overlap by chance across 32 features | ~0.094 |
| Global feature-rank correlation | −0.4331 |

> [!IMPORTANT]
> The two models showed some agreement on individual transactions, but their top-three feature overlap was only slightly above chance. Across the dataset, their feature rankings were negatively correlated. The Transformer’s explanations need further validation.

## Cost evaluation

The best recorded test run compared Vulcan with a rule that flags payments based on their amount. The test set included **3,078 fraudulent transactions** among **29,791 payments**.

### Cost assumptions

| Event | Assigned cost |
| :--- | ---: |
| Missed fraud | Full transaction amount |
| Incorrectly blocked legitimate payment | ₹500 + 2% of the transaction amount |
| Escalation to a human reviewer | ₹75 |

### Estimated test costs

| Measure | Amount |
| :--- | ---: |
| Amount-threshold baseline | ₹51,940,314 |
| Vulcan | ₹4,362,414 |
| Difference between displayed totals | **₹47,577,900** |
| Relative cost reduction | **91.6%** |

### Legitimate high-value payments

These trap cases are genuine payments large enough to trigger suspicion under a simple amount rule.

| Measure | Amount threshold | Vulcan |
| :--- | ---: | ---: |
| Legitimate trap cases | 1,583 | 1,583 |
| Wrongly flagged | 56.9% | **0.0%** |
| Estimated cost | ₹6,628,949 | **₹0** |

### Recommended actions

| Action | Test transactions |
| :--- | ---: |
| Auto-clear | 26,850 |
| Escalate for review | 1,604 |
| Auto-flag | 1,337 |

### Cost by fraud difficulty

| Difficulty | Fraud cases | Total cost | Mean cost per case |
| :--- | ---: | ---: | ---: |
| Easy | 1,206 | ₹1,992,392 | ₹1,652.07 |
| Medium | 1,252 | ₹1,276,091 | ₹1,019.24 |
| Hard | 620 | ₹1,093,856 | ₹1,764.28 |

## Project structure

| Folder | What it contains |
| :--- | :--- |
| [`data/raw/`](./data/raw/) | Generated entities and transaction batches |
| [`data/processed/`](./data/processed/) | Training, validation, and test data |
| [`data/schemas/`](./data/schemas/) | Feature definitions and sensitivity levels |
| [`src/data_generation/`](./src/data_generation/) | Code for generating entities, transactions, and fraud scenarios |
| [`src/models/`](./src/models/) | Tokenizer, Transformer, output heads, and training code |
| [`src/explainability/`](./src/explainability/) | TreeSHAP reference and explanation comparisons |
| [`src/evaluation/`](./src/evaluation/) | Cost metrics, ablation studies, and masking checks |
| [`src/api/`](./src/api/) | Evidence masking and explanation generation for each audience |
| [`configs/`](./configs/) | Model settings and cost assumptions |
| [`notebooks/`](./notebooks/) | Analysis and experiments |
| [`tests/`](./tests/) | Unit tests and checks for sensitive information |
| [`docs/`](./docs/) | Architecture notes, pitch, and supporting material |

## Local setup

In a Python virtual environment, run `python -m pip install -r requirements.txt`. With the trained model and validation data available, run `python -m uvicorn src.api.server:app --port 8000` and inspect `/docs`.
