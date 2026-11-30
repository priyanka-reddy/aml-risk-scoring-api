"""Load the serving model and score customers for the API.

Request data goes through the same feature engineering as training
(:func:`src.feature_engineering.build_customer_model_dataset`), so a customer
scored through the API gets the same features the model was trained on.
"""
import json
from dataclasses import dataclass

import joblib
import pandas as pd

from src.config import MEDIUM_RISK_FRACTION, MODEL_DATASET_FILE, ProjectPaths
from src.data_generation import (
    CASH_TRANSACTION_TYPES, INTERNATIONAL_TRANSACTION_TYPES, generate_geography_risk, is_high_risk_occupation,
    kyc_risk_rating,
)
from src.feature_engineering import build_customer_model_dataset
from src.pipeline import SELECTED_MODEL_FILE

# Customer features returned with each score, so an analyst can see what drove it.
INDICATOR_FEATURES = [
    "kyc_risk", "total_transactions", "cash_transaction_ratio", "max_cash_deposits_7d",
    "sub_threshold_deposit_count", "high_risk_country_transaction_count", "unusual_cash_deposit_count",
    "max_amount_to_customer_median",
]


class ModelNotAvailableError(RuntimeError):
    """No trained model; run ``python run_pipeline.py`` first."""


@dataclass
class CustomerScore:
    customer_id: str
    suspicious_probability: float
    flagged: bool
    risk_level: str
    indicators: dict


class AMLRiskScorer:
    def __init__(self, model, model_name, threshold, known_customers):
        self.model = model
        self.model_name = model_name
        self.threshold = threshold
        self.known_customers = known_customers.set_index("customer_id", drop=False)
        self.feature_columns = list(model.feature_names_in_)
        self.geography = generate_geography_risk()

    @classmethod
    def load(cls, paths=None):
        paths = paths or ProjectPaths.from_root()
        selection_path = paths.models / SELECTED_MODEL_FILE
        dataset_path = paths.processed_data / MODEL_DATASET_FILE
        missing = [str(p) for p in (selection_path, dataset_path) if not p.exists()]
        if missing:
            raise ModelNotAvailableError(f"Missing {', '.join(missing)}. Run `python run_pipeline.py` to train the models.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        model_path = paths.models / f"{selection['model']}.joblib"
        if not model_path.exists():
            raise ModelNotAvailableError(f"Missing {model_path}. Run `python run_pipeline.py` to train the models.")
        return cls(joblib.load(model_path), selection["model"], selection["threshold"], pd.read_csv(dataset_path))

    def risk_level(self, probability):
        if probability >= self.threshold:
            return "High"
        if probability >= self.threshold * MEDIUM_RISK_FRACTION:
            return "Medium"
        return "Low"

    def _score_rows(self, features):
        probabilities = self.model.predict_proba(features.reindex(columns=self.feature_columns))[:, 1]
        scores = []
        for (_, row), probability in zip(features.iterrows(), probabilities):
            probability = float(probability)
            scores.append(CustomerScore(
                customer_id=row["customer_id"],
                suspicious_probability=probability,
                flagged=probability >= self.threshold,
                risk_level=self.risk_level(probability),
                indicators={name: _to_python(row[name]) for name in INDICATOR_FEATURES},
            ))
        return scores

    def score_customer(self, profile, transactions):
        """Score one customer from a profile dict and a list of transaction dicts.

        ``cash_flag`` defaults to 1 for cash deposits/withdrawals, otherwise 0;
        ``international_flag`` defaults to 1 for international transfers or a
        counterparty outside the residence country.
        """
        customer = dict(profile)
        customer["high_risk_occupation_flag"] = is_high_risk_occupation(customer["segment"])
        customer["kyc_risk"] = kyc_risk_rating(
            customer["pep_flag"], customer["adverse_media_flag"],
            customer["high_risk_occupation_flag"], customer["residence_country"],
        )
        rows = []
        for i, txn in enumerate(transactions, start=1):
            txn = dict(txn)
            if txn.get("cash_flag") is None:
                txn["cash_flag"] = int(txn["transaction_type"] in CASH_TRANSACTION_TYPES)
            if txn.get("international_flag") is None:
                txn["international_flag"] = int(
                    txn["transaction_type"] in INTERNATIONAL_TRANSACTION_TYPES
                    or txn["counterparty_country"] != customer["residence_country"]
                )
            rows.append({"transaction_id": f"REQ{i:06d}", "customer_id": customer["customer_id"], **txn})
        features, _ = build_customer_model_dataset(
            pd.DataFrame([customer]), pd.DataFrame(rows), self.geography
        )
        return self._score_rows(features)[0]

    def score_known_customer(self, customer_id):
        """Score a customer in the training dataset; ``None`` if unknown."""
        if customer_id not in self.known_customers.index:
            return None
        return self._score_rows(self.known_customers.loc[[customer_id]])[0]


def _to_python(value):
    return value.item() if hasattr(value, "item") else value
