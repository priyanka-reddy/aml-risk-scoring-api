# Notebook migration notes

- Original notebook retained unchanged at `notebooks/archive/original_data_generation.ipynb` (reference only; not run by the pipeline, API or tests).
- Customer, transaction, geography-risk and alert generators extracted into `src/data_generation.py`.
- The final scenario labelling implementation from original notebook cells 19–25 extracted into `src/scenario_generation.py`; earlier cells 12–18 were superseded in the notebook by a reset/relabel pass.
- Customer-level aggregation and customer-relative transaction features extracted into `src/feature_engineering.py`.
- Train/test preparation and preprocessing pipelines moved to `src/preprocessing.py`.
- Logistic Regression and Random Forest training moved to `src/modeling.py`.
- Metrics, threshold selection, feature importance and scoring moved into dedicated modules; `src/pipeline.py` runs them end to end.
- Exploratory visualisations and ad-hoc printouts remain best suited to the notebook layer.

The modular pipeline preserves the core data-generation, feature and modelling rules. It reorganises execution into functions and writes outputs into repository-relative folders instead of the notebook's current working directory.

## Data and modelling fixes (2026-11-30)

These change the generated data and results compared with the original notebook:

1. **Flags follow the transaction type.** Notebook cell 4 sets `cash_flag = 1` for cash deposits/withdrawals and `international_flag = 1` for international transfers, but it sat outside the generation loop and had no effect, so e.g. a "Cash Deposit" could have `cash_flag = 0`. That rule is now applied inside the loop; other types keep the segment probabilities.
2. **Structuring creates its pattern.** The notebook searched for 3 existing cash-flagged transactions within 7 days and found them for only 4 of 100 customers. Structuring now converts 3–5 of the customer's transactions into 80,000–99,000 branch cash deposits within one 7-day window, so all 100 customers get a case. All scenario rows now also get a consistent channel, flags and counterparty.
3. **Fixed as-of date.** Onboarding dates and the transaction period used to end on the day of the run, so each day produced different data. They now end on `DEFAULT_AS_OF_DATE` (2026-11-30) unless `--as-of-date` is given.
4. **Threshold selection.** Thresholds were chosen on one validation split with about 33 positives, and recall ties went to the lowest (least precise) threshold, which cut Random Forest's test precision from 1.0 to 0.5 with no recall gain. Thresholds now come from 5-fold out-of-fold predictions on the whole training set, and recall ties go to the most precise threshold. The model with the best cross-validated PR-AUC becomes the serving model.
5. **Benign look-alikes.** Labels are rule-generated, and the features describe those rules, so the task was close to trivial. Three groups of 100 customers now get legitimate activity resembling each scenario (large one-off cash deposits, modest trade payments to high-risk countries, sub-threshold deposits a month apart), labelled normal.

A FastAPI service (`main.py`, `src/inference.py`) was added to serve the selected model.

## Refactor (2026-11-30)

Before the fixes above, the code was reorganised without changing results: with the same seed and date, all generated data, metrics, thresholds and predictions are identical to the previous version (Random Forest probabilities can differ in the last floating-point digit between any two runs because trees are combined in parallel).

- Settings, paths and column lists centralised in `src/config.py`.
- Generators use their own random generators instead of the global NumPy/`random` state.
- Transaction generation and the 7-day cash-deposit feature were sped up; a full run takes about half as long.
- `run_pipeline.py` accepts `--n-customers`, `--seed`, `--as-of-date`, `--data-dir` and `--output-dir`.
- Scenario validation raises `ValueError` instead of using `assert`.
