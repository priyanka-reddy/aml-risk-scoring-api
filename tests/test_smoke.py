from src.data_generation import generate_customers, generate_geography_risk, generate_transactions
from src.feature_engineering import build_customer_model_dataset
from src.scenario_generation import apply_aml_scenarios


def test_small_data_generation_and_features():
    customers = generate_customers(400, seed=7)
    transactions = generate_transactions(customers, seed=7, end_date="2025-12-31")
    assert len(customers) == 400 and len(transactions) > 0
    labelled = apply_aml_scenarios(customers, transactions, seed=7)
    assert {"aml_scenario", "is_suspicious", "scenario_id"}.issubset(labelled.columns)
    model_df, _ = build_customer_model_dataset(customers, labelled, generate_geography_risk())
    assert len(model_df) == len(customers)
    assert "suspicious_customer" in model_df.columns
