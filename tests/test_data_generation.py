import numpy as np
import pandas as pd
import pytest

from src.data_generation import (
    FIXED_CHANNELS, HIGH_RISK_COUNTRIES, _Chooser, generate_customers, generate_transactions,
)
from tests.conftest import AS_OF


@pytest.mark.parametrize("weights", [None, [0.1, 0.2, 0.3, 0.4], [0.10, 0.10, 0.25, 0.15, 0.25, 0.15, 0.0]])
def test_chooser_matches_numpy_choice(weights):
    items = [f"item{i}" for i in range(len(weights) if weights else 5)]
    fast, reference = np.random.RandomState(3), np.random.RandomState(3)
    chooser = _Chooser(items, weights)
    for _ in range(2000):
        assert chooser(fast) == reference.choice(items, p=weights)
    assert fast.random_sample() == reference.random_sample()  # random streams still aligned


def test_generation_is_reproducible(customers, transactions):
    again = generate_customers(500, seed=7, as_of_date=AS_OF)
    pd.testing.assert_frame_equal(customers, again)
    pd.testing.assert_frame_equal(transactions, generate_transactions(again, seed=7, end_date=AS_OF))


def test_generators_do_not_touch_global_random_state():
    np.random.seed(0)
    expected = np.random.random_sample()
    np.random.seed(0)
    generate_customers(20, seed=1, as_of_date=AS_OF)
    assert np.random.random_sample() == expected


def test_kyc_risk_rules(customers):
    high = (customers["pep_flag"] == 1) | (customers["adverse_media_flag"] == 1) | (customers["high_risk_occupation_flag"] == 1)
    medium = ~high & customers["residence_country"].isin(HIGH_RISK_COUNTRIES)
    expected = np.select([high, medium], ["High", "Medium"], default="Low")
    assert (customers["kyc_risk"] == expected).all()


def test_onboarding_dates_respect_as_of_date(customers):
    onboarding = pd.to_datetime(customers["onboarding_date"])
    assert onboarding.max() <= pd.Timestamp(AS_OF)
    assert onboarding.min() >= pd.Timestamp(AS_OF) - pd.DateOffset(years=5)


def test_transactions_within_period_and_after_onboarding(customers, transactions):
    dates = pd.to_datetime(transactions["transaction_date"])
    assert dates.min() >= pd.Timestamp("2024-01-01") and dates.max() <= pd.Timestamp(AS_OF)
    onboarding = transactions["customer_id"].map(customers.set_index("customer_id")["onboarding_date"])
    assert (dates >= pd.to_datetime(onboarding)).all()


def test_flags_follow_transaction_type(transactions):
    cash_types = transactions["transaction_type"].isin(["Cash Deposit", "Cash Withdrawal"])
    assert (transactions.loc[cash_types, "cash_flag"] == 1).all()
    transfers = transactions["transaction_type"] == "International Transfer"
    assert (transactions.loc[transfers, "international_flag"] == 1).all()


def test_default_as_of_date_is_fixed():
    first = generate_customers(30, seed=2)
    pd.testing.assert_frame_equal(first, generate_customers(30, seed=2))
    assert pd.to_datetime(first["onboarding_date"]).max() <= pd.Timestamp("2026-11-30")


def test_fixed_channels_and_international_counterparties(customers, transactions):
    for txn_type, channel in FIXED_CHANNELS.items():
        assert (transactions.loc[transactions["transaction_type"] == txn_type, "channel"] == channel).all()
    domestic = transactions["international_flag"] == 0
    residence = transactions["customer_id"].map(customers.set_index("customer_id")["residence_country"])
    assert (transactions.loc[domestic, "counterparty_country"] == residence[domestic]).all()
    assert (transactions.loc[~domestic, "counterparty_country"] != "India").all()


def test_alert_dates_fall_within_customer_activity(transactions, alerts):
    assert alerts["alert_id"].is_unique and len(alerts) <= 25
    activity = pd.to_datetime(transactions["transaction_date"]).groupby(transactions["customer_id"]).agg(["min", "max"])
    bounds = activity.loc[alerts["customer_id"]].reset_index(drop=True)
    alert_dates = pd.to_datetime(alerts["alert_date"])
    assert ((alert_dates >= bounds["min"]) & (alert_dates <= bounds["max"])).all()
