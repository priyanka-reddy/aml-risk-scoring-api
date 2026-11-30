"""Central configuration: paths, seeds, column names and modelling settings."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED = 42
N_CUSTOMERS = 10_000
TRANSACTION_START_DATE = "2024-01-01"

TARGET = "suspicious_customer"
# Identifier, target and transaction-level label columns that must never be model features.
NON_FEATURE_COLUMNS = ["customer_id", TARGET, "aml_scenario", "scenario_id", "is_suspicious"]

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25  # share of the training set held out for threshold tuning
TARGET_PRECISION = 0.60

MODEL_NAMES = ("logistic_regression", "random_forest")

RAW_FILES = {
    "customers": "customer_master.csv",
    "transactions": "transactions.csv",
    "geography": "geography_risk.csv",
    "alerts": "alert_history.csv",
}
MODEL_DATASET_FILE = "aml_customer_model_dataset.csv"


@dataclass(frozen=True)
class ProjectPaths:
    raw_data: Path
    processed_data: Path
    models: Path
    metrics: Path
    predictions: Path

    @classmethod
    def from_root(cls, root=PROJECT_ROOT, data_dir=None, output_dir=None):
        root = Path(root)
        data_dir = Path(data_dir) if data_dir else root / "data"
        output_dir = Path(output_dir) if output_dir else root / "outputs"
        return cls(
            raw_data=data_dir / "raw",
            processed_data=data_dir / "processed",
            models=output_dir / "models",
            metrics=output_dir / "metrics",
            predictions=output_dir / "predictions",
        )

    def create_dirs(self):
        for folder in (self.raw_data, self.processed_data, self.models, self.metrics, self.predictions):
            folder.mkdir(parents=True, exist_ok=True)
