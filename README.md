# AML Customer Risk Scoring

A machine-learning project and FastAPI service that scores bank customers for suspicious, money-laundering-like transaction behaviour. It generates a reproducible synthetic banking dataset (customers, transactions, country risk, historical alerts), injects illustrative AML scenarios together with *benign look-alike* behaviour, builds customer-level behavioural features, trains and compares Logistic Regression and Random Forest, tunes the alert threshold, and serves the best model through a REST API.

> **Important:** This is an educational prototype built entirely on synthetic data. It is not a production AML transaction-monitoring system, does not establish that anyone has committed financial crime, and must not be used for real customer decisions or regulatory reporting.

## Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py                # generate data, train, evaluate, select the serving model (~1 minute)
python -m uvicorn main:app --reload   # serve the API
```

Then open `http://127.0.0.1:8000/docs` to try the API.

## Project Structure

```text
├── main.py                  # FastAPI app
├── run_pipeline.py          # Generate data, train and evaluate (CLI)
├── src/
│   ├── config.py            # Paths, seeds, dates, column lists, modelling settings
│   ├── pipeline.py          # End-to-end orchestration
│   ├── data_generation.py   # Customers, transactions, country risk, alert history
│   ├── scenario_generation.py  # AML scenarios and benign look-alikes
│   ├── feature_engineering.py  # Customer-level behavioural features
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── threshold_optimization.py  # Cross-validated threshold and model selection
│   ├── explainability.py
│   ├── risk_scoring.py
│   └── inference.py         # Model loading and scoring for the API
├── notebooks/
│   ├── aml_project_walkthrough.ipynb    # Step-by-step walkthrough; calls src/ only
│   └── archive/                         # Original all-in-one notebook (reference only; not run)
├── data/                    # Generated data (not committed)
├── outputs/                 # Models, metrics, predictions (not committed)
├── tests/
├── MIGRATION_NOTES.md       # How the code evolved from the original notebook
├── pyproject.toml           # pytest configuration
└── requirements.txt
```

All the logic that runs lives in `src/`: `run_pipeline.py`, the API (`main.py`) and the tests all use it. The walkthrough notebook only calls `src/` functions. The original notebook in `notebooks/archive/` is kept for reference; nothing runs it, and it predates the fixes described in `MIGRATION_NOTES.md`.

## Setup

Use Python 3.10 or later:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

With Conda, create and activate an environment first, then install `requirements.txt` with pip.

## Synthetic Data

`python run_pipeline.py` writes these files to `data/raw/`:

| File | Contents |
| --- | --- |
| `customer_master.csv` | 10,000 customers across six segments (Retail Salaried, Self Employed, SME, Corporate, Private Banking, Cash Intensive Business) with occupation, income, residence country, PEP and adverse-media flags, and a KYC risk rating |
| `transactions.csv` | About 310,000 transactions from 1 January 2024 to the as-of date. Frequency, amount, transaction types and cash/international behaviour depend on the segment |
| `geography_risk.csv` | Country risk scores; Panama and the Cayman Islands are high risk |
| `alert_history.csv` | Historical alerts for 5% of customers (a reference table; not used as the target) |

Cash deposits and withdrawals are always cash transactions, and international transfers always have a foreign counterparty. Other transaction types are cash or international with the segment's probability.

### AML scenarios and benign look-alikes

Customers are shuffled and split into disjoint groups:

| Pattern | Customers | Label | What is injected |
| --- | --- | --- | --- |
| Structuring | 100 | Suspicious | 3–5 cash deposits of 80,000–99,000 (just below a 100,000 reporting threshold) within 7 days |
| Unusual cash deposit | 100 Cash Intensive Business customers | Suspicious | The largest transaction becomes a cash deposit of at least 5× its size and at least 500,000 |
| High-risk-country transfer | 100 | Suspicious | The largest transaction becomes a 100,000–1,000,000 SWIFT transfer to Panama or the Cayman Islands |
| Large cash deposit | 100 | Normal | A one-off cash deposit of 150,000–450,000 |
| High-risk-country trade | 100 | Normal | A 20,000–150,000 SWIFT payment to Panama or the Cayman Islands |
| Sub-threshold deposits | 100 | Normal | Two 80,000–99,000 cash deposits at least 30 days apart |

The look-alikes are legitimate activity that shares surface features with the suspicious scenarios. Without them, a model could score almost perfectly by re-learning a single labelling rule; with them, it has to combine signals (amount relative to the customer's own history, timing, destination and size).

The target, `suspicious_customer`, is 1 for the 300 customers with a suspicious scenario.

## Features

One row per customer (`data/processed/aml_customer_model_dataset.csv`):

- **Profile:** segment, occupation, age, income, residence country, PEP, adverse media, high-risk occupation, KYC risk
- **Activity:** transaction count, total/average/maximum amount and its spread, unique beneficiaries
- **Cash and cross-border:** cash, cash-deposit, international and high-risk-country counts and ratios, high-value counts
- **Structuring signals:** sub-threshold cash deposits (80,000–100,000) and the most cash deposits within any 7 days
- **Customer-relative:** largest transaction versus the customer's own average and median, maximum z-score, counts of unusually large transactions and cash deposits

## Modelling

1. Stratified 80/20 customer-level train/test split.
2. Logistic Regression (balanced class weights, scaled inputs) and Random Forest (200 trees, balanced subsamples).
3. **Threshold tuning:** 5-fold out-of-fold predictions over the whole training set; the threshold is the one with the highest recall at a precision of at least 0.60 (ties go to the most precise threshold).
4. **Serving model:** the model with the best cross-validated PR-AUC.
5. Evaluation on the held-out test set at both 0.5 and the tuned threshold.

### Results

With the default seed (42) and as-of date (2026-11-30), on 2,000 test customers (60 suspicious):

| Model | Threshold | Precision | Recall | PR-AUC | ROC-AUC | CV PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** (serving) | 0.296 (tuned) | 0.766 | 0.983 | 0.976 | 0.994 | 0.960 |
| Random Forest | 0.5 | 0.937 | 0.983 | | | |
| Logistic Regression | 0.779 (tuned) | 0.588 | 0.950 | 0.865 | 0.980 | 0.874 |
| Logistic Regression | 0.5 | 0.476 | 0.983 | | | |

At the tuned threshold, the Random Forest flags 77 test customers: 59 of the 60 suspicious ones and 18 false positives. By group:

| Test-set group | Customers | Flagged |
| --- | --- | --- |
| Structuring | 26 | 100% |
| Unusual cash deposit | 18 | 100% |
| High-risk-country transfer | 16 | 94% |
| Benign large cash deposit | 18 | 33% |
| Benign high-risk-country trade | 25 | 8% |
| Benign sub-threshold deposits | 18 | 0% |
| Other normal customers | 1,879 | 0.5% |

Almost half of the false positives (8 of 18) come from the benign look-alikes, although they are only 3% of normal test customers. This mirrors real alert workloads, where legitimate but unusual activity generates many alerts. The tuned threshold trades precision for recall compared with 0.5 on the training folds; on this test set both catch the same 59 cases.

## API

Train the model first (`python run_pipeline.py`), then:

```bash
python -m uvicorn main:app --reload
```

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | Service status |
| GET | `/health` | Whether a model is loaded, which one, and its threshold |
| POST | `/customers/score` | Score a customer from their profile and transactions |
| GET | `/customers/{customer_id}/risk` | Score a customer from the generated dataset (`CUST000001`–`CUST010000`) |

### Score a customer

`POST /customers/score`:

```json
{
  "customer_id": "NEW001",
  "segment": "Retail Salaried",
  "occupation": "Teacher",
  "age": 38,
  "annual_income": 900000,
  "residence_country": "India",
  "transactions": [
    {"transaction_date": "2026-10-01", "amount": 42000, "transaction_type": "Salary", "counterparty_country": "India", "beneficiary_id": "EMP1"},
    {"transaction_date": "2026-10-05", "amount": 2500, "transaction_type": "UPI Transfer", "counterparty_country": "India", "beneficiary_id": "SHOP1"},
    {"transaction_date": "2026-10-12", "amount": 91000, "transaction_type": "Cash Withdrawal", "counterparty_country": "India"},
    {"transaction_date": "2026-11-02", "amount": 95000, "transaction_type": "Cash Withdrawal", "counterparty_country": "India"},
    {"transaction_date": "2026-11-03", "amount": 3200, "transaction_type": "Card Payment", "counterparty_country": "India", "beneficiary_id": "SHOP2"}
  ]
}
```

Response:

```json
{
  "customer_id": "NEW001",
  "suspicious_probability": 0.2098,
  "flagged": false,
  "risk_level": "Medium",
  "threshold": 0.2961,
  "model": "random_forest",
  "indicators": {
    "kyc_risk": "Low",
    "total_transactions": 5,
    "cash_transaction_ratio": 0.4,
    "max_cash_deposits_7d": 0.0,
    "sub_threshold_deposit_count": 0,
    "high_risk_country_transaction_count": 0,
    "unusual_cash_deposit_count": 0,
    "max_amount_to_customer_median": 2.2619
  }
}
```

Request rules:

- `segment` is one of the six segments; `transaction_type` is one of the generator's types (e.g. `Cash Deposit`, `Cash Withdrawal`, `International Transfer`, `Salary`, `Vendor Payment`, `UPI Transfer`); `amount` must be positive; at least one transaction is required. Invalid input returns `422`.
- `pep_flag` and `adverse_media_flag` default to `false`. KYC risk and the high-risk-occupation flag are derived with the same rules as the generated data.
- `cash_flag` defaults to true for cash deposits and withdrawals; `international_flag` defaults to true for international transfers or a counterparty outside the residence country. Either can be set explicitly.
- Transactions without a `beneficiary_id` count as one shared unknown beneficiary.
- The customer's features are built with the same code as training. A test posts generated customers' raw data and checks the score matches the stored training row.

### Response fields

- `suspicious_probability`: the model's probability of suspicious activity.
- `flagged`: `true` when the probability reaches the tuned threshold, i.e. the customer would raise an alert.
- `risk_level`: `High` at or above the threshold, `Medium` from half the threshold, otherwise `Low`.
- `indicators`: the behavioural features most relevant to an investigator.

If no trained model is found, `/health` reports `degraded` and the scoring endpoints return `503`. To serve outputs from other locations, set `AML_API_DATA_DIR` and `AML_API_OUTPUT_DIR` to the directories passed to `run_pipeline.py`.

## Pipeline Options

```bash
python run_pipeline.py --n-customers 1000          # smaller development sample
python run_pipeline.py --seed 7                    # a different synthetic population
python run_pipeline.py --as-of-date 2027-06-30     # end the data period on another date
python run_pipeline.py --data-dir runs/a/data --output-dir runs/a/outputs
```

Outputs:

| Path | Contents |
| --- | --- |
| `outputs/models/{logistic_regression,random_forest}.joblib` | Trained pipelines |
| `outputs/models/selected_model.json` | Serving model, threshold and its scores |
| `outputs/metrics/model_comparison.csv` | Test metrics at the 0.5 threshold |
| `outputs/metrics/threshold_summary.json` | Tuned thresholds, CV PR-AUC and test metrics at the tuned threshold |
| `outputs/metrics/*_threshold_validation.csv` | Out-of-fold precision/recall at every threshold |
| `outputs/metrics/*_feature_importance.csv` | Coefficients / feature importances |
| `outputs/predictions/*_test_predictions.csv` | Test-set probabilities and flags |

## Reproducibility

Every random step has a fixed seed and its own random generator, and the data period ends on a fixed as-of date (2026-11-30 by default), so the same command always produces the same data, models and metrics. Random Forest probabilities can differ in the last floating-point digit between runs because trees are combined in parallel.

## Tests

```bash
python -m pytest -v
```

The tests cover data-generation rules and reproducibility, every scenario and look-alike pattern, features on hand-made data, threshold and model selection, an end-to-end pipeline run, and the API (validation, defaults, unknown customers, missing model, and train/serve feature consistency).

## Limitations

- All data and labels are synthetic and rule-generated. Results show how well the models separate the project's own scenarios from normal and look-alike behaviour, not real-world AML effectiveness.
- Customer-level random train/test splitting is used; there is no temporal validation, investigator feedback loop, SAR workflow, entity resolution, network analysis or production monitoring.
- The historical alert table is generated as reference data and is not used for training.

## Disclaimer

This project is for educational and portfolio purposes. It must not be used to make decisions about real customers or for regulatory reporting.
