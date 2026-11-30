"""End-to-end pipeline: generate data, label scenarios, build features, train, tune thresholds, evaluate."""
import json
import logging
from dataclasses import dataclass

import joblib
import pandas as pd

from src.config import DEFAULT_AS_OF_DATE, MODEL_DATASET_FILE, RAW_FILES, SEED, TARGET_PRECISION, ProjectPaths
from src.data_generation import generate_alert_history, generate_customers, generate_geography_risk, generate_transactions
from src.evaluation import evaluate_model, summary_row
from src.explainability import model_feature_importance
from src.feature_engineering import build_customer_model_dataset
from src.modeling import train_models
from src.preprocessing import prepare_train_test
from src.scenario_generation import apply_aml_scenarios
from src.threshold_optimization import select_serving_model, threshold_report, tune_thresholds

logger = logging.getLogger(__name__)

SELECTED_MODEL_FILE = "selected_model.json"


@dataclass
class SourceData:
    customers: pd.DataFrame
    transactions: pd.DataFrame  # scenario-labelled
    geography: pd.DataFrame
    alerts: pd.DataFrame


@dataclass
class PipelineResult:
    data: SourceData
    model_df: pd.DataFrame
    comparison: pd.DataFrame
    threshold_summary: dict
    selected_model: dict


def generate_source_data(n_customers, seed=SEED, as_of_date=DEFAULT_AS_OF_DATE):
    """Generate all source tables and apply the AML scenario labels."""
    customers = generate_customers(n_customers, seed=seed, as_of_date=as_of_date)
    transactions = generate_transactions(customers, seed=seed, end_date=as_of_date)
    alerts = generate_alert_history(customers, transactions, seed=seed)
    labelled = apply_aml_scenarios(customers, transactions, seed=seed)
    return SourceData(customers, labelled, generate_geography_risk(), alerts)


def save_source_data(data, model_df, paths):
    data.customers.to_csv(paths.raw_data / RAW_FILES["customers"], index=False)
    data.transactions.to_csv(paths.raw_data / RAW_FILES["transactions"], index=False)
    data.geography.to_csv(paths.raw_data / RAW_FILES["geography"], index=False)
    data.alerts.to_csv(paths.raw_data / RAW_FILES["alerts"], index=False)
    model_df.to_csv(paths.processed_data / MODEL_DATASET_FILE, index=False)


def train_and_evaluate(model_df, paths, target_precision=TARGET_PRECISION):
    """Train both models, evaluate them at 0.5 and at a tuned threshold, pick the serving model and save all outputs."""
    split = prepare_train_test(model_df)
    models = train_models(split)

    comparison, probabilities = [], {}
    for name, model in models.items():
        probabilities[name] = model.predict_proba(split.X_test)[:, 1]
        evaluation = evaluate_model(name, split.y_test, model.predict(split.X_test), probabilities[name])
        comparison.append(summary_row(evaluation))
        joblib.dump(model, paths.models / f"{name}.joblib")

    tuned = tune_thresholds(models, split.X_train, split.y_train, target_precision=target_precision)
    test_customers = model_df.loc[split.X_test.index, "customer_id"].to_numpy()
    threshold_summary = {}
    for name, model in models.items():
        threshold = tuned[name]["threshold"]
        threshold_summary[name] = {
            "selected_threshold": threshold,
            "cv_pr_auc": tuned[name]["cv_pr_auc"],
            "test_metrics": threshold_report(split.y_test, probabilities[name], threshold),
        }
        pd.DataFrame({
            "customer_id": test_customers,
            "actual": split.y_test.to_numpy(),
            "probability": probabilities[name],
            "predicted": (probabilities[name] >= threshold).astype(int),
        }).to_csv(paths.predictions / f"{name}_test_predictions.csv", index=False)
        tuned[name]["validation_results"].to_csv(paths.metrics / f"{name}_threshold_validation.csv", index=False)
        model_feature_importance(model).to_csv(paths.metrics / f"{name}_feature_importance.csv", index=False)

    comparison = pd.DataFrame(comparison)
    comparison.to_csv(paths.metrics / "model_comparison.csv", index=False)
    with open(paths.metrics / "threshold_summary.json", "w") as f:
        json.dump(threshold_summary, f, indent=2, default=float)

    serving = select_serving_model(tuned)
    test = threshold_summary[serving]["test_metrics"]
    selected_model = {
        "model": serving,
        "threshold": tuned[serving]["threshold"],
        "target_precision": target_precision,
        "cv_pr_auc": tuned[serving]["cv_pr_auc"],
        "test_precision": test["precision"],
        "test_recall": test["recall"],
    }
    (paths.models / SELECTED_MODEL_FILE).write_text(json.dumps(selected_model, indent=2), encoding="utf-8")
    logger.info("Serving model: %s (threshold %.3f, CV PR-AUC %.3f)", serving, selected_model["threshold"], selected_model["cv_pr_auc"])
    return comparison, threshold_summary, selected_model


def run_pipeline(n_customers=10_000, paths=None, seed=SEED, as_of_date=DEFAULT_AS_OF_DATE):
    """Run every stage and write all data and outputs under ``paths``."""
    paths = paths or ProjectPaths.from_root()
    paths.create_dirs()

    logger.info("Generating %d customers and their transactions", n_customers)
    data = generate_source_data(n_customers, seed=seed, as_of_date=as_of_date)

    logger.info("Building customer-level features")
    model_df, _ = build_customer_model_dataset(data.customers, data.transactions, data.geography)
    save_source_data(data, model_df, paths)

    logger.info("Training and evaluating models")
    comparison, threshold_summary, selected_model = train_and_evaluate(model_df, paths)
    return PipelineResult(data, model_df, comparison, threshold_summary, selected_model)
