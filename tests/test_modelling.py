import json

import joblib
import pandas as pd

from src.config import NON_FEATURE_COLUMNS, ProjectPaths
from src.preprocessing import feature_matrix
from src.risk_scoring import score_customers
from src.pipeline import run_pipeline
from src.threshold_optimization import select_threshold, threshold_report
from tests.conftest import AS_OF


def test_select_threshold_prefers_recall_above_target_precision():
    table = pd.DataFrame({
        "threshold": [0.2, 0.4, 0.6, 0.8],
        "precision": [0.3, 0.6, 0.7, 0.9],
        "recall": [1.0, 0.9, 0.7, 0.4],
        "f1_score": [0.46, 0.72, 0.70, 0.55],
    })
    assert select_threshold(table, 0.6)["threshold"] == 0.4
    assert select_threshold(table, 0.95)["threshold"] == 0.4  # none qualifies: best F1


def test_threshold_report_counts():
    report = threshold_report(pd.Series([1, 1, 0, 0]), pd.Series([0.9, 0.2, 0.7, 0.1]).to_numpy(), 0.5)
    assert (report["true_positives"], report["false_negatives"], report["false_positives"], report["true_negatives"]) == (1, 1, 1, 1)


def test_feature_matrix_excludes_labels_and_ids():
    df = pd.DataFrame({c: [0] for c in NON_FEATURE_COLUMNS + ["age"]})
    assert list(feature_matrix(df).columns) == ["age"]


def test_end_to_end_pipeline(tmp_path):
    paths = ProjectPaths.from_root(root=tmp_path)
    result = run_pipeline(n_customers=800, paths=paths, seed=11, as_of_date=AS_OF)

    assert set(result.comparison["model"]) == {"logistic_regression", "random_forest"}
    summary = json.loads((paths.metrics / "threshold_summary.json").read_text())
    for name in ("logistic_regression", "random_forest"):
        assert 0 < summary[name]["selected_threshold"] <= 1
        model = joblib.load(paths.models / f"{name}.joblib")
        predictions = pd.read_csv(paths.predictions / f"{name}_test_predictions.csv")
        assert len(predictions) == 160 and predictions["probability"].between(0, 1).all()
        scored = score_customers(model, result.model_df, threshold=summary[name]["selected_threshold"])
        assert len(scored) == 800
    for name in ["customer_master", "transactions", "geography_risk", "alert_history"]:
        assert (paths.raw_data / f"{name}.csv").exists()
    assert (paths.processed_data / "aml_customer_model_dataset.csv").exists()
