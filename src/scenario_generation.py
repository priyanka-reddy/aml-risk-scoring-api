"""Illustrative AML scenario labelling (structuring, unusual cash deposits, high-risk-country transfers).

Reproduces the final scenario implementation from notebook cells 19–25. An
earlier attempt in cells 12–18 was reset by those cells and is not used.
"""
import numpy as np
import pandas as pd

from src.config import SEED
from src.data_generation import HIGH_RISK_COUNTRIES

CUSTOMERS_PER_SCENARIO = 100
STRUCTURING_DEPOSITS = 3
STRUCTURING_WINDOW_DAYS = 7
STRUCTURING_AMOUNT_RANGE = (80_000, 99_000)      # just below a 100,000 reporting threshold
UNUSUAL_CASH_MIN_AMOUNT = 500_000
UNUSUAL_CASH_MULTIPLIER = 5
HIGH_RISK_TRANSFER_AMOUNT_RANGE = (100_000, 1_000_000)


def _label(tx, index, scenario, scenario_id):
    tx.loc[index, "aml_scenario"] = scenario
    tx.loc[index, "is_suspicious"] = 1
    tx.loc[index, "scenario_id"] = scenario_id


def _find_structuring_window(cash_txns):
    """Index of the first ``STRUCTURING_DEPOSITS`` cash transactions falling within one window, or None."""
    dates = cash_txns["transaction_date"]
    for start in dates:
        window = cash_txns[(dates >= start) & (dates <= start + pd.Timedelta(days=STRUCTURING_WINDOW_DAYS))]
        if len(window) >= STRUCTURING_DEPOSITS:
            return window.head(STRUCTURING_DEPOSITS).index
    return None


def _apply_structuring(tx, customer_ids, rs):
    counter = 1
    for customer_id in customer_ids:
        cash = tx[(tx["customer_id"] == customer_id) & (tx["cash_flag"] == 1)].sort_values("transaction_date")
        if len(cash) < STRUCTURING_DEPOSITS:
            continue
        selected = _find_structuring_window(cash)
        if selected is None:
            continue
        tx.loc[selected, "transaction_type"] = "Cash Deposit"
        tx.loc[selected, "cash_flag"] = 1
        tx.loc[selected, "amount"] = rs.uniform(*STRUCTURING_AMOUNT_RANGE, size=STRUCTURING_DEPOSITS).round(2)
        _label(tx, selected, "Structuring", f"STR{counter:04d}")
        counter += 1


def _apply_unusual_cash_deposits(tx, customer_ids):
    """Turn each customer's largest normal transaction into a very large cash deposit."""
    counter = 1
    for customer_id in customer_ids:
        normal = tx[(tx["customer_id"] == customer_id) & (tx["aml_scenario"] == "Normal")]
        if normal.empty:
            continue
        idx = normal["amount"].idxmax()
        unusual_amount = max(UNUSUAL_CASH_MIN_AMOUNT, tx.loc[idx, "amount"] * UNUSUAL_CASH_MULTIPLIER)
        tx.loc[idx, "transaction_type"] = "Cash Deposit"
        tx.loc[idx, "cash_flag"] = 1
        tx.loc[idx, "amount"] = unusual_amount
        _label(tx, idx, "Unusual Cash Deposit", f"CASH{counter:04d}")
        counter += 1


def _apply_high_risk_transfers(tx, customer_ids, rs):
    """Turn each customer's largest normal transaction into a transfer to a high-risk country."""
    counter = 1
    for customer_id in customer_ids:
        normal = tx[(tx["customer_id"] == customer_id) & (tx["aml_scenario"] == "Normal")]
        if normal.empty:
            continue
        idx = normal["amount"].idxmax()
        scenario_id = f"INTL{counter:04d}"
        counter += 1
        tx.loc[idx, "transaction_type"] = "International Transfer"
        tx.loc[idx, "channel"] = "SWIFT"
        tx.loc[idx, "amount"] = rs.uniform(*HIGH_RISK_TRANSFER_AMOUNT_RANGE)
        tx.loc[idx, "counterparty_country"] = rs.choice(HIGH_RISK_COUNTRIES)
        tx.loc[idx, "international_flag"] = 1
        _label(tx, idx, "High Risk Country Transfer", scenario_id)


def validate_structuring(tx):
    """Every structuring case must have at least 3 deposits within the window."""
    for scenario_id, group in tx[tx["aml_scenario"] == "Structuring"].groupby("scenario_id"):
        dates = group["transaction_date"]
        if len(group) < STRUCTURING_DEPOSITS or (dates.max() - dates.min()).days > STRUCTURING_WINDOW_DAYS:
            raise ValueError(f"Structuring scenario {scenario_id} violates the deposit/window rule")


def apply_aml_scenarios(customer_df, transaction_df, seed=SEED):
    """Label transactions with illustrative AML scenarios.

    Adds ``aml_scenario``, ``is_suspicious`` and ``scenario_id``. Customers are
    shuffled once and split into three disjoint groups of 100:

    - Structuring: 3 cash transactions within 7 days become deposits of 80,000–99,000.
    - Unusual cash deposit: applied to Cash Intensive Business customers not in
      the other two groups (the second group of the shuffle is not used).
    - High-risk-country transfer: the largest normal transaction becomes a
      SWIFT transfer of 100,000–1,000,000 to Panama or the Cayman Islands.
    """
    rs = np.random.RandomState(seed)
    tx = transaction_df.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])
    tx["aml_scenario"] = "Normal"
    tx["is_suspicious"] = 0
    tx["scenario_id"] = None

    customer_ids = customer_df["customer_id"].tolist()
    rs.shuffle(customer_ids)
    n = CUSTOMERS_PER_SCENARIO
    structuring_customers = customer_ids[:n]
    international_customers = customer_ids[2 * n:3 * n]

    _apply_structuring(tx, structuring_customers, rs)

    excluded = set(structuring_customers) | set(international_customers)
    cash_business = customer_df.loc[
        (customer_df["segment"] == "Cash Intensive Business") & ~customer_df["customer_id"].isin(excluded),
        "customer_id",
    ].tolist()
    _apply_unusual_cash_deposits(tx, cash_business[:n])

    _apply_high_risk_transfers(tx, international_customers, rs)

    validate_structuring(tx)
    return tx
