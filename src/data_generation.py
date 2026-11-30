"""Synthetic customer, transaction, geography-risk and alert-history generation.

Each generator uses its own random generators instead of the global
NumPy/``random`` state, so calling one generator never changes the output of
another. With the same seed and as-of date the output is always identical.
"""
import random

import numpy as np
import pandas as pd
from faker import Faker

from src.config import DEFAULT_AS_OF_DATE, SEED, TRANSACTION_START_DATE

# ---------------------------------------------------------------------------
# Customer profiles
# ---------------------------------------------------------------------------
SEGMENTS = {
    "Retail Salaried": 0.55,
    "Self Employed": 0.15,
    "SME": 0.15,
    "Corporate": 0.05,
    "Private Banking": 0.05,
    "Cash Intensive Business": 0.05,
}
OCCUPATIONS = {
    "Retail Salaried": ["Software Engineer", "Teacher", "Doctor", "Government Employee", "Bank Employee", "Professor"],
    "Self Employed": ["Consultant", "Lawyer", "Architect", "Freelancer", "Chartered Accountant"],
    "SME": ["Restaurant", "Trader", "Manufacturer", "Distributor", "Wholesaler"],
    "Corporate": ["Large Enterprise"],
    "Private Banking": ["Investor", "Business Owner", "Executive"],
    "Cash Intensive Business": ["Jewellery", "Hotel", "Petrol Pump", "Liquor Store", "Supermarket"],
}
INCOME_RANGES = {
    "Retail Salaried": (400_000, 2_500_000),
    "Self Employed": (500_000, 4_000_000),
    "SME": (2_000_000, 20_000_000),
    "Corporate": (50_000_000, 1_000_000_000),
    "Private Banking": (10_000_000, 200_000_000),
    "Cash Intensive Business": (2_000_000, 50_000_000),
}
COUNTRIES = ["India", "USA", "UK", "Singapore", "UAE", "Germany", "Canada", "Hong Kong", "Panama", "Cayman Islands"]
COUNTRY_WEIGHTS = [0.80, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.01, 0.01, 0.01]
HIGH_RISK_COUNTRIES = ["Panama", "Cayman Islands"]

# ---------------------------------------------------------------------------
# Transaction behaviour
# ---------------------------------------------------------------------------
SEGMENT_BEHAVIOR = {
    "Retail Salaried": {"avg_transactions": 18, "median_amount": 3000, "cash_probability": 0.10, "international_probability": 0.01},
    "Self Employed": {"avg_transactions": 25, "median_amount": 8000, "cash_probability": 0.15, "international_probability": 0.04},
    "SME": {"avg_transactions": 55, "median_amount": 25000, "cash_probability": 0.20, "international_probability": 0.10},
    "Corporate": {"avg_transactions": 100, "median_amount": 100000, "cash_probability": 0.03, "international_probability": 0.30},
    "Private Banking": {"avg_transactions": 30, "median_amount": 75000, "cash_probability": 0.05, "international_probability": 0.20},
    "Cash Intensive Business": {"avg_transactions": 60, "median_amount": 15000, "cash_probability": 0.45, "international_probability": 0.05},
}
AMOUNT_SIGMA = 0.8
TRANSACTION_TYPES = {
    "Retail Salaried": ["Salary", "UPI Transfer", "Card Payment", "Utility Payment", "Cash Withdrawal", "Domestic Transfer"],
    "Self Employed": ["Client Payment", "Vendor Payment", "Cash Deposit", "Cash Withdrawal", "Domestic Transfer", "Utility Payment"],
    "SME": ["Vendor Payment", "Customer Receipt", "Cash Deposit", "Cash Withdrawal", "Payroll", "GST Payment", "Domestic Transfer"],
    "Corporate": ["Vendor Payment", "Payroll", "International Transfer", "Treasury Transfer", "GST Payment", "Domestic Transfer"],
    "Private Banking": ["Investment", "International Transfer", "Domestic Transfer", "Card Payment", "Cash Withdrawal"],
    "Cash Intensive Business": ["Cash Deposit", "Cash Withdrawal", "Vendor Payment", "Customer Receipt", "Domestic Transfer"],
}
TRANSACTION_WEIGHTS = {
    "Retail Salaried": [0.15, 0.25, 0.25, 0.15, 0.10, 0.10],
    "Self Employed": [0.20, 0.20, 0.15, 0.10, 0.20, 0.15],
    "SME": [0.25, 0.20, 0.15, 0.08, 0.12, 0.10, 0.10],
    "Corporate": [0.25, 0.20, 0.20, 0.15, 0.05, 0.15],
    "Private Banking": [0.25, 0.20, 0.20, 0.20, 0.15],
    "Cash Intensive Business": [0.30, 0.10, 0.20, 0.10, 0.30],
}
# Transaction types that always involve cash / always cross borders. Other types are
# cash or international with the segment's cash/international probability.
CASH_TRANSACTION_TYPES = {"Cash Deposit", "Cash Withdrawal"}
INTERNATIONAL_TRANSACTION_TYPES = {"International Transfer"}
CHANNELS = ["Branch", "ATM", "Mobile Banking", "Internet Banking", "UPI", "POS", "SWIFT"]
CHANNEL_WEIGHTS = [0.10, 0.10, 0.25, 0.15, 0.25, 0.15, 0.00]
# Transaction types with a fixed channel; all others draw from CHANNEL_WEIGHTS.
FIXED_CHANNELS = {"Cash Deposit": "Branch", "Cash Withdrawal": "ATM", "International Transfer": "SWIFT"}
# International counterparties are any country except India.
INTERNATIONAL_COUNTERPARTY_COUNTRIES = COUNTRIES[1:]
MERCHANT_CATEGORIES = ["Retail", "Utilities", "Healthcare", "Travel", "Education", "Wholesale", "Manufacturing", "Food", "Investment", "Other"]

# ---------------------------------------------------------------------------
# Geography risk and alerts
# ---------------------------------------------------------------------------
GEOGRAPHY_RISK = [
    ["India", "Low", 1, 0], ["USA", "Low", 1, 0], ["UK", "Low", 1, 0], ["Singapore", "Low", 1, 0],
    ["Germany", "Low", 1, 0], ["Canada", "Low", 1, 0], ["UAE", "Medium", 3, 0], ["Hong Kong", "Medium", 3, 0],
    ["Panama", "High", 5, 1], ["Cayman Islands", "High", 5, 1],
]
ALERT_TYPES = [
    "Unusual Cash Deposits", "Structuring", "High Risk Country Transfer",
    "Large Transaction", "Dormant Account Activity", "Unusual Transaction Frequency",
]
ALERT_RATE = 0.05  # share of customers with a historical alert
CONFIRMATION_PROBABILITY = {"High": 0.40, "Medium": 0.15, "Low": 0.05}


class _Chooser:
    """Draw from a fixed list exactly as ``RandomState.choice(items, p=weights)`` would.

    ``RandomState.choice`` re-validates its arguments on every call, which made
    the per-transaction loop slow. This reproduces its algorithm (one
    ``random_sample`` draw against the normalised cumulative weights, or one
    ``randint`` draw when unweighted), so the random stream and results are identical.
    """

    def __init__(self, items, weights=None):
        self.items = np.array(items)
        if weights is None:
            self.cdf = None
        else:
            cdf = np.array(weights, dtype=np.float64).cumsum()
            cdf /= cdf[-1]
            self.cdf = cdf

    def __call__(self, rs):
        if self.cdf is None:
            return self.items[rs.randint(0, len(self.items))]
        return self.items[self.cdf.searchsorted(rs.random_sample(), side="right")]


def kyc_risk_rating(pep_flag, adverse_media_flag, high_risk_occupation_flag, residence_country):
    """KYC risk: High for PEPs, adverse media or high-risk occupations; Medium for high-risk residence."""
    if pep_flag or adverse_media_flag or high_risk_occupation_flag:
        return "High"
    if residence_country in HIGH_RISK_COUNTRIES:
        return "Medium"
    return "Low"


def is_high_risk_occupation(segment):
    return int(segment == "Cash Intensive Business")


def generate_customers(n_customers=10_000, seed=SEED, as_of_date=DEFAULT_AS_OF_DATE):
    """Generate the customer master. Onboarding dates fall in the five years before ``as_of_date``."""
    rng = random.Random(seed)
    rs = np.random.RandomState(seed)
    fake = Faker()
    fake.seed_instance(seed)
    end = pd.Timestamp(as_of_date).date()
    onboarding_bounds = {"start_date": (pd.Timestamp(end) - pd.DateOffset(years=5)).date(), "end_date": end}

    segment_names, segment_weights = list(SEGMENTS), list(SEGMENTS.values())
    rows = []
    for i in range(1, n_customers + 1):
        segment = rs.choice(segment_names, p=segment_weights)
        occupation = rng.choice(OCCUPATIONS[segment])
        income = rng.randint(*INCOME_RANGES[segment])
        country = rs.choice(COUNTRIES, p=COUNTRY_WEIGHTS)
        age = rng.randint(21, 75)
        onboarding = fake.date_between(**onboarding_bounds)
        pep = int(rs.choice([0, 1], p=[0.99, 0.01]))
        adverse = int(rs.choice([0, 1], p=[0.985, 0.015]))
        high_risk_occupation = is_high_risk_occupation(segment)
        kyc_risk = kyc_risk_rating(pep, adverse, high_risk_occupation, country)

        rows.append({
            "customer_id": f"CUST{i:06d}",
            "segment": segment,
            "occupation": occupation,
            "age": age,
            "annual_income": income,
            "residence_country": country,
            "pep_flag": pep,
            "adverse_media_flag": adverse,
            "high_risk_occupation_flag": high_risk_occupation,
            "kyc_risk": kyc_risk,
            "onboarding_date": onboarding,
        })
    return pd.DataFrame(rows)


def generate_transactions(customer_df, seed=SEED, start_date=TRANSACTION_START_DATE, end_date=DEFAULT_AS_OF_DATE):
    """Generate transactions from each customer's segment behaviour.

    Transactions fall between ``start_date`` (or the customer's onboarding date,
    if later) and ``end_date``. Cash deposits and withdrawals are always
    cash-flagged and international transfers always international-flagged;
    other types are flagged with the segment's cash/international probability.
    International transactions have a non-Indian counterparty.
    """
    rs = np.random.RandomState(seed)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    type_choosers = {s: _Chooser(TRANSACTION_TYPES[s], TRANSACTION_WEIGHTS[s]) for s in TRANSACTION_TYPES}
    choose_channel = _Chooser(CHANNELS, CHANNEL_WEIGHTS)
    choose_counterparty = _Chooser(INTERNATIONAL_COUNTERPARTY_COUNTRIES)
    choose_merchant = _Chooser(MERCHANT_CATEGORIES)
    log_medians = {s: np.log(b["median_amount"]) for s, b in SEGMENT_BEHAVIOR.items()}

    columns = {name: [] for name in (
        "transaction_id", "customer_id", "transaction_date", "amount", "transaction_type", "channel",
        "counterparty_country", "merchant_category", "cash_flag", "international_flag", "beneficiary_id", "device_id",
    )}
    counter = 1
    for customer in customer_df.itertuples(index=False):
        segment = customer.segment
        behavior = SEGMENT_BEHAVIOR[segment]
        n_transactions = int(rs.poisson(behavior["avg_transactions"]))
        earliest = max(start, pd.to_datetime(customer.onboarding_date))
        if earliest > end:
            continue
        span_days = (end - earliest).days
        dates = earliest + pd.to_timedelta(rs.randint(0, span_days + 1, n_transactions), unit="D")

        customer_id = customer.customer_id
        for date in dates:
            amount = round(float(rs.lognormal(log_medians[segment], AMOUNT_SIGMA)), 2)
            txn_type = type_choosers[segment](rs)
            if txn_type in CASH_TRANSACTION_TYPES:
                cash_flag = 1
            else:
                cash_flag = int(rs.binomial(1, behavior["cash_probability"]))
            if txn_type in INTERNATIONAL_TRANSACTION_TYPES:
                international_flag = 1
            else:
                international_flag = int(rs.binomial(1, behavior["international_probability"]))
            channel = FIXED_CHANNELS.get(txn_type) or choose_channel(rs)
            counterparty = choose_counterparty(rs) if international_flag else customer.residence_country

            columns["transaction_id"].append(f"TXN{counter:09d}")
            columns["customer_id"].append(customer_id)
            columns["transaction_date"].append(date)
            columns["amount"].append(amount)
            columns["transaction_type"].append(txn_type)
            columns["channel"].append(channel)
            columns["counterparty_country"].append(counterparty)
            columns["merchant_category"].append(choose_merchant(rs))
            columns["cash_flag"].append(cash_flag)
            columns["international_flag"].append(international_flag)
            columns["beneficiary_id"].append(f"BEN_{customer_id}_{rs.randint(1, 20):03d}")
            columns["device_id"].append(f"DEV_{customer_id}_{rs.randint(1, 4):02d}")
            counter += 1
    return pd.DataFrame(columns)


def generate_geography_risk():
    """Country risk reference table."""
    return pd.DataFrame(GEOGRAPHY_RISK, columns=["country", "country_risk", "risk_score", "high_risk_flag"])


def generate_alert_history(customer_df, transaction_df, seed=SEED):
    """Generate historical alerts for a random ``ALERT_RATE`` share of customers.

    Each alert date falls within the customer's transaction period; customers
    without transactions get no alert.
    """
    rs = np.random.RandomState(seed)
    n_alerts = int(len(customer_df) * ALERT_RATE)
    selected = customer_df.sample(n=min(n_alerts, len(customer_df)), random_state=seed)
    activity = (
        pd.to_datetime(transaction_df["transaction_date"])
        .groupby(transaction_df["customer_id"])
        .agg(["min", "max"])
    )

    rows = []
    for customer_id in selected["customer_id"]:
        alert_type = rs.choice(ALERT_TYPES)
        if alert_type in ["Structuring", "High Risk Country Transfer"]:
            risk = rs.choice(["Medium", "High"], p=[0.30, 0.70])
        else:
            risk = rs.choice(["Low", "Medium", "High"], p=[0.20, 0.50, 0.30])
        status = rs.choice(["Open", "Under Review", "Closed"], p=[0.20, 0.30, 0.50])
        confirmed = int(rs.binomial(1, CONFIRMATION_PROBABILITY[risk]))
        if customer_id not in activity.index:
            continue
        first, last = activity.loc[customer_id, "min"], activity.loc[customer_id, "max"]
        alert_date = first + pd.Timedelta(days=rs.randint(0, max(1, (last - first).days + 1)))
        rows.append({
            "alert_id": f"ALT{len(rows) + 1:06d}",
            "customer_id": customer_id,
            "alert_date": alert_date,
            "alert_type": alert_type,
            "risk_level": risk,
            "alert_status": status,
            "confirmed_suspicious": confirmed,
        })
    return pd.DataFrame(rows)
