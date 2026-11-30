# Notebook migration notes

- Original notebook retained unchanged at `notebooks/original_data_generation.ipynb`.
- Customer and transaction generators extracted into `src/data_generation.py`.
- The final scenario labelling implementation from original notebook cells 19–25 extracted into `src/scenario_generation.py`; earlier cells 12–18 were superseded in the notebook by a reset/relabel pass.
- Customer-level aggregation and customer-relative transaction features extracted into `src/feature_engineering.py`.
- Train/test preparation and preprocessing pipelines moved to `src/preprocessing.py`.
- Logistic Regression and Random Forest training moved to `src/modeling.py`.
- Metrics, threshold selection, feature importance and scoring moved into dedicated modules.
- Exploratory visualisations and ad-hoc printouts remain best suited to the notebook layer.

The modular pipeline preserves the core data-generation, feature and modelling rules. It reorganises execution into functions and writes outputs into repository-relative folders instead of the notebook's current working directory.
