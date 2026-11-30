# Notebook migration notes

- Original notebook retained unchanged at `notebooks/original_data_generation.ipynb`.
- Customer, transaction, geography-risk and alert generators extracted into `src/data_generation.py`.
- The final scenario labelling implementation from original notebook cells 19–25 extracted into `src/scenario_generation.py`; earlier cells 12–18 were superseded in the notebook by a reset/relabel pass.
- Customer-level aggregation and customer-relative transaction features extracted into `src/feature_engineering.py`.
- Train/test preparation and preprocessing pipelines moved to `src/preprocessing.py`.
- Logistic Regression and Random Forest training moved to `src/modeling.py`.
- Metrics, threshold selection, feature importance and scoring moved into dedicated modules; `src/pipeline.py` runs them end to end.
- Exploratory visualisations and ad-hoc printouts remain best suited to the notebook layer.

The modular pipeline preserves the core data-generation, feature and modelling rules. It reorganises execution into functions and writes outputs into repository-relative folders instead of the notebook's current working directory.

## Notebook behaviour carried over unchanged

- Notebook cell 4 sets `cash_flag = 1` for cash deposits/withdrawals and `international_flag = 1` for international transfers, but it is a standalone cell outside the generation loop and has no effect. As in the notebook, both flags are drawn independently of the transaction type.
- Onboarding dates and the transaction period end on the day the pipeline runs unless `--as-of-date` is given, so default runs on different days produce different data.

## Refactor (2026-11-30)

The code was reorganised without changing results: with the same seed and date, all generated data, metrics, thresholds and predictions are identical to the previous version (Random Forest probabilities can differ in the last floating-point digit between any two runs because trees are combined in parallel).

- Settings, paths and column lists centralised in `src/config.py`.
- Generators use their own random generators instead of the global NumPy/`random` state.
- Transaction generation and the 7-day cash-deposit feature were sped up; a full run takes about half as long.
- `run_pipeline.py` accepts `--n-customers`, `--seed`, `--as-of-date`, `--data-dir` and `--output-dir`.
- Scenario validation raises `ValueError` instead of using `assert`.
