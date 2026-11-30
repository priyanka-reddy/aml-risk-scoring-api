import numpy as np
import pandas as pd
import pytest

from src.data_generation import HIGH_RISK_COUNTRIES, generate_geography_risk
from src.feature_engineering import build_customer_model_dataset, enrich_transactions, max_cash_deposits_in_window
from src.scenario_generation import apply_aml_scenarios, validate_structuring


@pytest.fixture(scope="module")
def labelled(customers, transactions):
    return apply_aml_scenarios(customers, transactions, seed=7)


def test_scenarios_only_change_labelled_rows(transactions, labelled):
    normal = labelled["aml_scenario"] == "Normal"
    original = transactions.copy()
    original["transaction_date"] = pd.to_datetime(original["transaction_date"])
    pd.testing.assert_frame_equal(labelled.loc[normal, original.columns], original.loc[normal])
    assert (labelled.loc[~normal, "is_suspicious"] == 1).all() and (labelled.loc[normal, "is_suspicious"] == 0).all()


def test_scenario_rules(customers, labelled):
    structuring = labelled[labelled["aml_scenario"] == "Structuring"]
    assert structuring["amount"].between(80_000, 99_000).all() and (structuring["cash_flag"] == 1).all()
    validate_structuring(labelled)

    cash = labelled[labelled["aml_scenario"] == "Unusual Cash Deposit"]
    assert (cash["amount"] >= 500_000).all() and (cash["transaction_type"] == "Cash Deposit").all()
    segments = cash["customer_id"].map(customers.set_index("customer_id")["segment"])
    assert (segments == "Cash Intensive Business").all()

    transfers = labelled[labelled["aml_scenario"] == "High Risk Country Transfer"]
    assert transfers["counterparty_country"].isin(HIGH_RISK_COUNTRIES).all()
    assert (transfers["channel"] == "SWIFT").all() and transfers["amount"].between(100_000, 1_000_000).all()

    customers_per_scenario = labelled[labelled["is_suspicious"] == 1].groupby("aml_scenario")["customer_id"].unique()
    groups = [set(ids) for ids in customers_per_scenario]
    assert all(a.isdisjoint(b) for i, a in enumerate(groups) for b in groups[i + 1:])


def test_validate_structuring_rejects_spread_out_deposits():
    tx = pd.DataFrame({
        "aml_scenario": ["Structuring"] * 3,
        "scenario_id": ["STR0001"] * 3,
        "transaction_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-20"]),
    })
    with pytest.raises(ValueError, match="STR0001"):
        validate_structuring(tx)


def test_max_cash_deposits_in_window():
    tx = pd.DataFrame({
        "customer_id": ["A"] * 4 + ["B"] * 2 + ["C"],
        "transaction_date": pd.to_datetime([
            "2025-01-01", "2025-01-03", "2025-01-07", "2025-01-20",   # A: 3 within 7 days
            "2025-01-01", "2025-01-15",                               # B: never 2 within 7 days
            "2025-01-01",                                             # C: no cash deposits
        ]),
        "cash_deposit_flag": [1, 1, 1, 1, 1, 1, 0],
    })
    result = max_cash_deposits_in_window(tx).set_index("customer_id")["max_cash_deposits_7d"]
    assert result.to_dict() == {"A": 3.0, "B": 1.0, "C": 0.0}


def test_enrich_transactions_flags():
    tx = pd.DataFrame({
        "transaction_date": ["2025-01-01"] * 4,
        "amount": [85_000, 120_000, 85_000, 50],
        "transaction_type": ["Cash Deposit", "International Transfer", "Vendor Payment", "Cash Deposit"],
        "counterparty_country": ["India", "Panama", "Atlantis", "UAE"],
    })
    out = enrich_transactions(tx, generate_geography_risk())
    assert out["sub_threshold_deposit_flag"].tolist() == [1, 0, 0, 0]
    assert out["high_value_flag"].tolist() == [0, 1, 0, 0]
    assert out["high_risk_country_flag"].tolist() == [0, 1, 0, 0]
    assert out["geography_risk_score"].tolist() == [1, 5, 1, 3]  # unknown country defaults to 1


def test_model_dataset(customers, labelled):
    model_df, _ = build_customer_model_dataset(customers, labelled, generate_geography_risk())
    assert len(model_df) == len(customers) and model_df["customer_id"].is_unique
    numeric = model_df.select_dtypes("number")
    assert not numeric.isna().any().any() and np.isfinite(numeric.to_numpy()).all()

    flagged = set(labelled.loc[labelled["is_suspicious"] == 1, "customer_id"])
    assert set(model_df.loc[model_df["suspicious_customer"] == 1, "customer_id"]) == flagged
    assert (model_df["cash_transaction_ratio"].between(0, 1)).all()
    assert "aml_scenario" not in model_df and "is_suspicious" not in model_df
