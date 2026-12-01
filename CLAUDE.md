# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Educational AML (anti-money-laundering) customer risk-scoring prototype built entirely on **synthetic** data: generate a banking dataset, inject suspicious AML scenarios plus benign look-alikes, build customer-level features, train Logistic Regression and Random Forest, tune the alert threshold, and serve the selected model via FastAPI. Python ≥ 3.10. No linter/formatter is configured.

## Commands

```bash
pip install -r requirements.txt
python run_pipeline.py                      # full run: data -> features -> train -> tune -> outputs (~1 min)
python run_pipeline.py --n-customers 1000   # fast dev run; also --seed, --as-of-date, --data-dir, --output-dir
python -m uvicorn main:app --reload         # API at http://127.0.0.1:8000/docs (needs a pipeline run first)

python -m pytest -v                                       # all tests
python -m pytest tests/test_api.py -v                     # one file
python -m pytest tests/test_api.py::test_known_customer_lookup -v   # one test
```

`pyproject.toml` sets `pythonpath = ["."]`, so modules import as `src.<module>` from the repo root.

## Architecture

All runnable logic is in `src/`; `run_pipeline.py` (CLI), `main.py` (API), the tests and `notebooks/aml_project_walkthrough.ipynb` only call into it. `notebooks/archive/original_data_generation.ipynb` is reference only — nothing runs it and it predates the fixes in `MIGRATION_NOTES.md`; don't port behaviour from it.

**Pipeline flow** (`src/pipeline.py::run_pipeline`):
1. `data_generation` → customers, transactions, geography risk, alert history (alerts are reference data, never the target).
2. `scenario_generation.apply_aml_scenarios` → shuffles customers into disjoint groups of 100: three suspicious scenarios (structuring, unusual cash deposit, high-risk-country transfer) and three benign look-alikes labelled normal. Target `suspicious_customer` = 1 for the 300 suspicious customers. The look-alikes exist so the task isn't trivially re-learning a labelling rule — keep them when changing scenarios.
3. `feature_engineering.build_customer_model_dataset` → one row per customer.
4. `preprocessing.prepare_train_test` → stratified 80/20 split; `feature_matrix` drops `config.NON_FEATURE_COLUMNS` (IDs, target and scenario-label columns). Any new label/leakage column must be added there.
5. `modeling.train_models` → sklearn Pipelines (preprocessor + estimator), saved as `.joblib`.
6. `threshold_optimization` → 5-fold out-of-fold probabilities on the training set; threshold = highest recall at precision ≥ `TARGET_PRECISION` (0.60), ties to the most precise threshold. Serving model = best CV PR-AUC, written to `outputs/models/selected_model.json`.

**Train/serve consistency:** `src/inference.py::AMLRiskScorer` scores API requests by running them through the *same* `build_customer_model_dataset` used in training, and derives `kyc_risk` / `high_risk_occupation_flag` / default `cash_flag` / `international_flag` with the same helpers from `data_generation`. A test (`test_posted_customer_matches_training_features`) posts generated customers' raw data and checks scores match the stored training rows — feature changes must keep both paths identical. Known-customer lookups (`GET /customers/{id}/risk`) read `data/processed/aml_customer_model_dataset.csv`.

**API (`main.py`):** `create_app(paths)` builds the app; module-level `app = create_app()` loads from default paths or `AML_API_DATA_DIR` / `AML_API_OUTPUT_DIR`. With no trained model the app still starts: `/health` reports `degraded` and scoring returns 503. Request enums (`segment`, `transaction_type`) come from `data_generation.SEGMENTS` / `TRANSACTION_TYPES`. Risk level: High ≥ threshold, Medium ≥ `MEDIUM_RISK_FRACTION` × threshold.

**Configuration:** seeds, sizes, dates, column lists and modelling settings are in `src/config.py`; paths via `ProjectPaths.from_root(data_dir=..., output_dir=...)`. Scenario/feature constants (amount ranges, windows, group size) live at the top of `scenario_generation.py` and `feature_engineering.py`.

## Conventions

- **Reproducibility is a core requirement.** Every random step takes a `seed` and uses its own generator (no global NumPy/`random` state), and data ends on a fixed `DEFAULT_AS_OF_DATE` (2026-11-30) rather than today. Preserve this when adding randomness. RF probabilities may differ in the last float digit between runs (parallel trees).
- Results tables in `README.md` correspond to seed 42 / default as-of date; update them if a change alters data or metrics, and record data/modelling behaviour changes in `MIGRATION_NOTES.md`.
- Validation raises `ValueError` rather than using `assert`.
- `data/` and `outputs/` contents are generated and git-ignored.
- Tests share a session-scoped `trained` fixture (`tests/conftest.py`) that runs the full pipeline on 800 customers into a temp dir; use it rather than the repo's `outputs/`.

## Project Rules

- Never add Co-Authored-By, Claude-Session or "Generated with Claude Code" lines to commit messages or pull request descriptions.
- This is a portfolio project for ML engineer roles in banking, themed "audit-ready ML": every prediction must be traceable, explainable and reproducible.
- Every new feature gets pytest tests. Run the full test suite before saying a task is done.
- Keep the existing train/serve consistency test passing.
- Never log raw customer identifiers or personal data. Hash IDs if they must be logged.
- Pin dependency versions in requirements.txt.
- When you finish a task, summarise what changed and why, in plain language, so the author can explain it in an interview.