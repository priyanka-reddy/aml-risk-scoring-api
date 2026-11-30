import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.config import ProjectPaths


@pytest.fixture(scope="module")
def client(trained):
    paths, _ = trained
    return TestClient(create_app(paths))


def customer_payload(result, customer_id):
    """Request body built from a customer in the generated data, with explicit flags."""
    profile = result.data.customers.set_index("customer_id").loc[customer_id]
    txns = result.data.transactions[result.data.transactions["customer_id"] == customer_id]
    return {
        "customer_id": customer_id,
        "segment": profile["segment"],
        "occupation": profile["occupation"],
        "age": int(profile["age"]),
        "annual_income": float(profile["annual_income"]),
        "residence_country": profile["residence_country"],
        "pep_flag": bool(profile["pep_flag"]),
        "adverse_media_flag": bool(profile["adverse_media_flag"]),
        "transactions": [
            {
                "transaction_date": pd.Timestamp(t.transaction_date).date().isoformat(),
                "amount": float(t.amount),
                "transaction_type": t.transaction_type,
                "counterparty_country": t.counterparty_country,
                "beneficiary_id": t.beneficiary_id,
                "cash_flag": bool(t.cash_flag),
                "international_flag": bool(t.international_flag),
            }
            for t in txns.itertuples()
        ],
    }


def test_home_and_health(client):
    assert client.get("/").json()["status"] == "success"
    health = client.get("/health").json()
    assert health["status"] == "healthy" and health["model"] in {"logistic_regression", "random_forest"}


def test_known_customer_lookup(client):
    body = client.get("/customers/CUST000001/risk").json()
    assert body["customer_id"] == "CUST000001"
    assert 0 <= body["suspicious_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["flagged"] == (body["suspicious_probability"] >= body["threshold"])
    assert "max_cash_deposits_7d" in body["indicators"]


def test_unknown_customer_returns_404(client):
    assert client.get("/customers/CUST999999/risk").status_code == 404


def test_posted_customer_matches_training_features(client, trained):
    """Scoring a customer's raw data through the API must give the same result as the stored training row."""
    _, result = trained
    suspicious = result.model_df.loc[result.model_df["suspicious_customer"] == 1, "customer_id"].iloc[:3].tolist()
    normal = result.model_df.loc[result.model_df["suspicious_customer"] == 0, "customer_id"].iloc[:3].tolist()
    for customer_id in suspicious + normal:
        posted = client.post("/customers/score", json=customer_payload(result, customer_id)).json()
        stored = client.get(f"/customers/{customer_id}/risk").json()
        assert posted["suspicious_probability"] == pytest.approx(stored["suspicious_probability"], abs=1e-4)
        assert posted["risk_level"] == stored["risk_level"]
        assert posted["indicators"].pop("kyc_risk") == stored["indicators"].pop("kyc_risk")
        assert posted["indicators"] == pytest.approx(stored["indicators"])


def test_flags_default_from_transaction_type(client):
    payload = {
        "segment": "Cash Intensive Business", "occupation": "Jewellery", "age": 45, "annual_income": 5_000_000,
        "residence_country": "India",
        "transactions": [
            {"transaction_date": "2026-01-0%d" % d, "amount": 95_000, "transaction_type": "Cash Deposit",
             "counterparty_country": "India"} for d in (1, 3, 5)
        ] + [{"transaction_date": "2026-02-01", "amount": 20_000, "transaction_type": "International Transfer",
              "counterparty_country": "Panama"}],
    }
    body = client.post("/customers/score", json=payload).json()
    assert body["customer_id"] == "NEW"
    indicators = body["indicators"]
    assert indicators["max_cash_deposits_7d"] == 3 and indicators["sub_threshold_deposit_count"] == 3
    assert indicators["high_risk_country_transaction_count"] == 1 and indicators["kyc_risk"] == "High"
    assert indicators["cash_transaction_ratio"] == pytest.approx(0.75)


@pytest.mark.parametrize("change", [
    {"segment": "Unknown Segment"},
    {"age": 10},
    {"transactions": []},
    {"transactions": [{"transaction_date": "2026-01-01", "amount": -5, "transaction_type": "Cash Deposit", "counterparty_country": "India"}]},
    {"transactions": [{"transaction_date": "2026-01-01", "amount": 5, "transaction_type": "Bitcoin", "counterparty_country": "India"}]},
])
def test_invalid_input_returns_422(client, change):
    payload = {
        "segment": "SME", "occupation": "Trader", "age": 40, "annual_income": 3_000_000, "residence_country": "India",
        "transactions": [{"transaction_date": "2026-01-01", "amount": 5000, "transaction_type": "Vendor Payment", "counterparty_country": "India"}],
    } | change
    assert client.post("/customers/score", json=payload).status_code == 422


def test_missing_model_returns_503(tmp_path):
    client = TestClient(create_app(ProjectPaths.from_root(root=tmp_path)))
    health = client.get("/health").json()
    assert health["status"] == "degraded" and "run_pipeline.py" in health["detail"]
    assert client.get("/customers/CUST000001/risk").status_code == 503
