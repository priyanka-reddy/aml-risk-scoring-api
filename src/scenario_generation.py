"""Illustrative AML scenarios and benign look-alike behaviour.

Customers are shuffled once and split into disjoint groups of 100:

========  =============================  ==============================================
Group     Pattern                        Label
========  =============================  ==============================================
0         Structuring                    suspicious
1         (spare; not modified)          normal
2         High-risk-country transfer     suspicious
3         Benign large cash deposit      normal (look-alike of unusual cash deposits)
4         Benign high-risk-country trade normal (look-alike of high-risk transfers)
5         Benign sub-threshold deposits  normal (look-alike of structuring)
========  =============================  ==============================================

Unusual cash deposits are applied to Cash Intensive Business customers who are
in none of the groups above. The look-alikes are legitimate activity that shares
surface features with the suspicious scenarios, so a model has to learn the
combination of signals rather than any single rule.
"""
import numpy as np
import pandas as pd

from src.config import SEED
from src.data_generation import HIGH_RISK_COUNTRIES

GROUP_SIZE = 100

STRUCTURING_DEPOSITS = (3, 5)                     # inclusive range of deposits per case
STRUCTURING_WINDOW_DAYS = 7
STRUCTURING_AMOUNT_RANGE = (80_000, 99_000)      # just below a 100,000 reporting threshold
UNUSUAL_CASH_MIN_AMOUNT = 500_000
UNUSUAL_CASH_MULTIPLIER = 5
HIGH_RISK_TRANSFER_AMOUNT_RANGE = (100_000, 1_000_000)

BENIGN_CASH_AMOUNT_RANGE = (150_000, 450_000)
BENIGN_TRANSFER_AMOUNT_RANGE = (20_000, 150_000)
BENIGN_SUB_THRESHOLD_DEPOSITS = 2
BENIGN_MIN_GAP_DAYS = 30                          # well outside the structuring window


def _label(tx, index, scenario, scenario_id):
    tx.loc[index, "aml_scenario"] = scenario
    tx.loc[index, "is_suspicious"] = 1
    tx.loc[index, "scenario_id"] = scenario_id


def _make_branch_cash_deposit(tx, index, amount, residence_country):
    """Turn transactions into domestic cash deposits at a branch."""
    tx.loc[index, "transaction_type"] = "Cash Deposit"
    tx.loc[index, "channel"] = "Branch"
    tx.loc[index, "cash_flag"] = 1
    tx.loc[index, "international_flag"] = 0
    tx.loc[index, "counterparty_country"] = residence_country
    tx.loc[index, "amount"] = amount


def _make_swift_transfer(tx, index, amount, country):
    tx.loc[index, "transaction_type"] = "International Transfer"
    tx.loc[index, "channel"] = "SWIFT"
    tx.loc[index, "cash_flag"] = 0
    tx.loc[index, "international_flag"] = 1
    tx.loc[index, "counterparty_country"] = country
    tx.loc[index, "amount"] = amount


def _customer_rows(tx, customer_id, normal_only=True):
    rows = tx[tx["customer_id"] == customer_id]
    return rows[rows["aml_scenario"] == "Normal"] if normal_only else rows


def _apply_structuring(tx, customer_ids, residence, rs):
    """Several just-below-threshold cash deposits within one 7-day window.

    Existing transactions are converted and moved into a window inside the
    customer's active period, so every customer with enough transactions gets a case.
    """
    low, high = STRUCTURING_DEPOSITS
    counter = 1
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id)
        n_deposits = rs.randint(low, high + 1)
        if len(rows) < n_deposits:
            continue
        first, last = rows["transaction_date"].min(), rows["transaction_date"].max()
        latest_start = max(0, (last - first).days - STRUCTURING_WINDOW_DAYS)
        window_start = first + pd.Timedelta(days=rs.randint(0, latest_start + 1))
        offsets = np.sort(rs.randint(0, STRUCTURING_WINDOW_DAYS + 1, n_deposits))
        dates = [min(window_start + pd.Timedelta(days=int(d)), last) for d in offsets]

        selected = rs.choice(rows.index, size=n_deposits, replace=False)
        tx.loc[selected, "transaction_date"] = dates
        amounts = rs.uniform(*STRUCTURING_AMOUNT_RANGE, size=n_deposits).round(2)
        _make_branch_cash_deposit(tx, selected, amounts, residence[customer_id])
        _label(tx, selected, "Structuring", f"STR{counter:04d}")
        counter += 1


def _apply_unusual_cash_deposits(tx, customer_ids, residence):
    """The customer's largest transaction becomes a cash deposit of at least 5x its size."""
    counter = 1
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id)
        if rows.empty:
            continue
        idx = rows["amount"].idxmax()
        amount = max(UNUSUAL_CASH_MIN_AMOUNT, tx.loc[idx, "amount"] * UNUSUAL_CASH_MULTIPLIER)
        _make_branch_cash_deposit(tx, idx, amount, residence[customer_id])
        _label(tx, idx, "Unusual Cash Deposit", f"CASH{counter:04d}")
        counter += 1


def _apply_high_risk_transfers(tx, customer_ids, rs):
    """The customer's largest transaction becomes a large SWIFT transfer to a high-risk country."""
    counter = 1
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id)
        if rows.empty:
            continue
        idx = rows["amount"].idxmax()
        amount = rs.uniform(*HIGH_RISK_TRANSFER_AMOUNT_RANGE)
        _make_swift_transfer(tx, idx, amount, rs.choice(HIGH_RISK_COUNTRIES))
        _label(tx, idx, "High Risk Country Transfer", f"INTL{counter:04d}")
        counter += 1


def _apply_benign_large_cash(tx, customer_ids, residence, rs):
    """A one-off large but plausible cash deposit (e.g. a property sale or seasonal takings)."""
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id)
        if rows.empty:
            continue
        idx = rows["amount"].idxmax()
        _make_branch_cash_deposit(tx, idx, round(rs.uniform(*BENIGN_CASH_AMOUNT_RANGE), 2), residence[customer_id])
        tx.loc[idx, "benign_pattern"] = "Large Cash Deposit"


def _apply_benign_high_risk_trade(tx, customer_ids, rs):
    """A modest, legitimate trade payment to a high-risk country."""
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id)
        if rows.empty:
            continue
        idx = rs.choice(rows.index)
        _make_swift_transfer(tx, idx, round(rs.uniform(*BENIGN_TRANSFER_AMOUNT_RANGE), 2), rs.choice(HIGH_RISK_COUNTRIES))
        tx.loc[idx, "benign_pattern"] = "High Risk Country Trade"


def _apply_benign_sub_threshold(tx, customer_ids, residence, rs):
    """Two just-below-threshold cash deposits at least a month apart (not structuring)."""
    for customer_id in customer_ids:
        rows = _customer_rows(tx, customer_id).sort_values("transaction_date")
        if len(rows) < BENIGN_SUB_THRESHOLD_DEPOSITS:
            continue
        first = rows.index[0]
        later = rows[rows["transaction_date"] >= rows.loc[first, "transaction_date"] + pd.Timedelta(days=BENIGN_MIN_GAP_DAYS)]
        selected = [first] + ([rs.choice(later.index)] if not later.empty else [])
        amounts = rs.uniform(*STRUCTURING_AMOUNT_RANGE, size=len(selected)).round(2)
        _make_branch_cash_deposit(tx, selected, amounts, residence[customer_id])
        tx.loc[selected, "benign_pattern"] = "Sub-threshold Deposits"


def validate_structuring(tx):
    """Every structuring case must have at least the minimum deposits within the window."""
    for scenario_id, group in tx[tx["aml_scenario"] == "Structuring"].groupby("scenario_id"):
        dates = group["transaction_date"]
        if len(group) < STRUCTURING_DEPOSITS[0] or (dates.max() - dates.min()).days > STRUCTURING_WINDOW_DAYS:
            raise ValueError(f"Structuring scenario {scenario_id} violates the deposit/window rule")


def apply_aml_scenarios(customer_df, transaction_df, seed=SEED):
    """Label transactions with AML scenarios and add benign look-alike activity.

    Adds ``aml_scenario`` ("Normal" or the scenario name), ``is_suspicious``,
    ``scenario_id`` and ``benign_pattern`` (the look-alike pattern, if any).
    """
    rs = np.random.RandomState(seed)
    tx = transaction_df.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])
    tx["aml_scenario"] = "Normal"
    tx["is_suspicious"] = 0
    tx["scenario_id"] = None
    tx["benign_pattern"] = None
    residence = customer_df.set_index("customer_id")["residence_country"]

    customer_ids = customer_df["customer_id"].tolist()
    rs.shuffle(customer_ids)
    groups = [customer_ids[i * GROUP_SIZE:(i + 1) * GROUP_SIZE] for i in range(6)]
    structuring, _, international, benign_cash, benign_trade, benign_deposits = groups

    _apply_structuring(tx, structuring, residence, rs)

    in_groups = set().union(*groups)
    cash_business = customer_df.loc[
        (customer_df["segment"] == "Cash Intensive Business") & ~customer_df["customer_id"].isin(in_groups),
        "customer_id",
    ].tolist()
    _apply_unusual_cash_deposits(tx, cash_business[:GROUP_SIZE], residence)
    _apply_high_risk_transfers(tx, international, rs)

    _apply_benign_large_cash(tx, benign_cash, residence, rs)
    _apply_benign_high_risk_trade(tx, benign_trade, rs)
    _apply_benign_sub_threshold(tx, benign_deposits, residence, rs)

    validate_structuring(tx)
    return tx
