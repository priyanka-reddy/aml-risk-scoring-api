"""AML Customer Risk Scoring API."""
import datetime as dt
import logging
import os
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ProjectPaths
from src.data_generation import SEGMENTS, TRANSACTION_TYPES
from src.inference import AMLRiskScorer, ModelNotAvailableError

API_VERSION = "1.0.0"
logger = logging.getLogger(__name__)

Segment = Literal[tuple(SEGMENTS)]
TransactionType = Literal[tuple(sorted({t for types in TRANSACTION_TYPES.values() for t in types}))]


class TransactionInput(BaseModel):
    transaction_date: dt.date
    amount: float = Field(gt=0)
    transaction_type: TransactionType
    counterparty_country: str
    beneficiary_id: str = Field(default="UNKNOWN", description="Transactions without one count as a single unknown beneficiary")
    cash_flag: Optional[bool] = Field(default=None, description="Default: true for cash deposits/withdrawals")
    international_flag: Optional[bool] = Field(
        default=None, description="Default: true for international transfers or a foreign counterparty"
    )


class CustomerInput(BaseModel):
    customer_id: str = "NEW"
    segment: Segment
    occupation: str
    age: int = Field(ge=18, le=120)
    annual_income: float = Field(ge=0)
    residence_country: str
    pep_flag: bool = False
    adverse_media_flag: bool = False
    transactions: list[TransactionInput] = Field(min_length=1, max_length=10_000)


class RiskScore(BaseModel):
    customer_id: str
    suspicious_probability: float
    flagged: bool
    risk_level: Literal["Low", "Medium", "High"]
    threshold: float
    model: str
    indicators: dict


def _default_paths():
    return ProjectPaths.from_root(
        data_dir=os.environ.get("AML_API_DATA_DIR"),
        output_dir=os.environ.get("AML_API_OUTPUT_DIR"),
    )


def create_app(paths=None):
    """Build the API. If no trained model is found, the app still starts and reports it."""
    app = FastAPI(
        title="AML Customer Risk Scoring API",
        version=API_VERSION,
        description="Scores customers for suspicious activity with a model trained on synthetic data. "
                    "For education and demonstration only.",
    )
    try:
        scorer = AMLRiskScorer.load(paths or _default_paths())
        load_error = None
    except ModelNotAvailableError as exc:
        scorer, load_error = None, str(exc)
        logger.warning("Model not loaded: %s", load_error)

    def require_scorer():
        if scorer is None:
            raise HTTPException(status_code=503, detail=load_error)
        return scorer

    def to_response(score):
        return RiskScore(
            customer_id=score.customer_id,
            suspicious_probability=round(score.suspicious_probability, 4),
            flagged=score.flagged,
            risk_level=score.risk_level,
            threshold=round(scorer.threshold, 4),
            model=scorer.model_name,
            indicators=score.indicators,
        )

    @app.get("/")
    def home():
        return {"message": "AML Customer Risk Scoring API is running", "status": "success"}

    @app.get("/health")
    def health():
        body = {
            "status": "healthy" if scorer else "degraded",
            "service": "aml-customer-risk-scoring-api",
            "version": API_VERSION,
            "model_loaded": scorer is not None,
        }
        if scorer:
            body.update(model=scorer.model_name, threshold=round(scorer.threshold, 4))
        else:
            body["detail"] = load_error
        return body

    @app.post("/customers/score", response_model=RiskScore)
    def score_customer(customer: CustomerInput):
        """Score a customer from their profile and transaction history."""
        model = require_scorer()
        profile = customer.model_dump(exclude={"transactions"})
        profile["pep_flag"] = int(profile["pep_flag"])
        profile["adverse_media_flag"] = int(profile["adverse_media_flag"])
        transactions = []
        for txn in customer.transactions:
            row = txn.model_dump()
            row["transaction_date"] = row["transaction_date"].isoformat()
            for flag in ("cash_flag", "international_flag"):
                if row[flag] is not None:
                    row[flag] = int(row[flag])
            transactions.append(row)
        return to_response(model.score_customer(profile, transactions))

    @app.get("/customers/{customer_id}/risk", response_model=RiskScore)
    def known_customer_risk(customer_id: str):
        """Score a customer from the generated dataset (e.g. CUST000001)."""
        score = require_scorer().score_known_customer(customer_id)
        if score is None:
            raise HTTPException(status_code=404, detail=f"Customer {customer_id!r} not found")
        return to_response(score)

    return app


app = create_app()
