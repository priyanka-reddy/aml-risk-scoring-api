# Financial Crime & AML Risk Scoring System

A synthetic-data machine-learning project that identifies customers whose transaction behaviour matches selected anti-money-laundering (AML) scenarios. The project creates customer, transaction, geography-risk and historical-alert datasets; labels illustrative suspicious transaction scenarios; aggregates transaction behaviour into customer-level features; and compares Logistic Regression with Random Forest.

> **Important:** This is an educational prototype built with synthetic data. It is not a production AML transaction-monitoring system, does not establish that a person has committed financial crime, and must not be used for real customer decisions or regulatory reporting.

## Project workflow

1. Generate 10,000 synthetic customers using segment-specific profiles and KYC attributes.
2. Generate transactions using segment-level transaction frequency, amount and channel distributions.
3. Add geography-risk reference data and generate historical alert records.
4. Apply illustrative labels for structuring, unusual cash deposits and high-risk-country transfers.
5. Aggregate transaction behaviour into customer-level features, including cash/international ratios, high-risk geography exposure, 7-day cash-deposit counts and customer-relative amount features.
6. Split the customer-level dataset into stratified train/test sets and preprocess numeric/categorical variables.
7. Train Logistic Regression and Random Forest pipelines.
8. Compare precision, recall, F1, PR-AUC and ROC-AUC; select validation thresholds against a target precision of 0.60.
9. Export feature importance, threshold metrics and test-set customer scores.

## Repository structure

```text
financial-crime-aml-risk-scoring/
├── data/
│   ├── raw/                 # Generated source tables
│   └── processed/           # Customer-level modelling dataset
├── notebooks/
│   └── original_data_generation.ipynb  # Original notebook, preserved unchanged
├── src/
│   ├── data_generation.py
│   ├── scenario_generation.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── threshold_optimization.py
│   ├── explainability.py
│   └── risk_scoring.py
├── outputs/
│   ├── models/
│   ├── metrics/
│   └── predictions/
├── tests/
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

If you use Anaconda, you can instead create and activate a Conda environment, then install `requirements.txt` with pip.

## Run

```bash
python run_pipeline.py
```

By default, the pipeline generates 10,000 customers. To run a smaller development sample, import and call `main`:

```bash
python -c "from run_pipeline import main; main(n_customers=1000)"
```

Run the smoke test:

```bash
pytest -q
```

## Outputs

- `data/raw/customer_master.csv`
- `data/raw/transactions.csv`
- `data/raw/geography_risk.csv`
- `data/raw/alert_history.csv`
- `data/processed/aml_customer_model_dataset.csv`
- `outputs/models/` trained model pipelines
- `outputs/metrics/model_comparison.csv` model comparison
- `outputs/metrics/*_threshold_validation.csv` validation threshold curves
- `outputs/metrics/*_feature_importance.csv` model feature importance
- `outputs/metrics/threshold_summary.json` selected thresholds and test metrics
- `outputs/predictions/` test-set probabilities and flags

## Modelling notes and limitations

- The synthetic scenario labels are rule-generated. The models therefore learn patterns embedded in the scenario-generation logic; performance on this dataset is not evidence of real-world AML effectiveness.
- Historical alert records are generated as a separate synthetic reference table. The current supervised target is derived from the scenario-labelled transactions aggregated to customer level.
- The notebook's later scenario implementation (cells 19–25) is retained. An earlier scenario-label attempt (cells 12–18) was reset by the later cells in the original notebook and is not run twice in the modular pipeline.
- Threshold selection uses a validation split carved out of the training data, with target precision 0.60, then reports performance on the held-out test set.
- Customer-level train/test splitting is used. No temporal validation, investigator feedback loop, SAR workflow, entity resolution, graph analysis or production monitoring is implemented.

## Resume-ready project description

Developed a synthetic-data AML customer risk-scoring system using Python and scikit-learn, engineering transaction-behaviour and customer-relative features and comparing Logistic Regression and Random Forest models using precision-recall metrics and validation-based threshold optimisation.
