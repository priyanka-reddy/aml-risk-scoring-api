"""Customer-level AML features from transactions, geography risk and customer profiles."""
import numpy as np
import pandas as pd

from src.config import TARGET

HIGH_VALUE_AMOUNT = 100_000
SUB_THRESHOLD_RANGE = (80_000, 100_000)   # cash deposits just below the reporting threshold
CASH_DEPOSIT_WINDOW = "7D"
UNUSUAL_ZSCORE = 3
UNUSUAL_RELATIVE_AMOUNT = 3

PROFILE_COLUMNS = [
    "customer_id", "segment", "occupation", "age", "annual_income", "residence_country",
    "pep_flag", "adverse_media_flag", "high_risk_occupation_flag", "kyc_risk",
]
RATIO_FEATURES = {
    "cash_transaction_ratio": "cash_transaction_count",
    "international_transaction_ratio": "international_transaction_count",
    "high_risk_country_ratio": "high_risk_country_transaction_count",
    "high_value_transaction_ratio": "high_value_transaction_count",
}


def _safe_divide(numerator, denominator):
    """Divide, treating zero denominators and infinite results as 0."""
    return (numerator / denominator.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)


def enrich_transactions(transactions, geography):
    """Add geography risk and transaction-level indicator flags."""
    tx = transactions.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])
    tx = tx.merge(
        geography[["country", "risk_score", "high_risk_flag"]],
        left_on="counterparty_country", right_on="country", how="left",
    )
    tx = tx.rename(columns={"risk_score": "geography_risk_score", "high_risk_flag": "high_risk_country_flag"})
    tx = tx.drop(columns=["country"], errors="ignore")
    tx["geography_risk_score"] = tx["geography_risk_score"].fillna(1)
    tx["high_risk_country_flag"] = tx["high_risk_country_flag"].fillna(0)

    is_cash_deposit = tx["transaction_type"] == "Cash Deposit"
    tx["log_amount"] = np.log1p(tx["amount"])
    tx["cash_deposit_flag"] = is_cash_deposit.astype(int)
    tx["international_transfer_flag"] = (tx["transaction_type"] == "International Transfer").astype(int)
    tx["high_value_flag"] = (tx["amount"] >= HIGH_VALUE_AMOUNT).astype(int)
    low, high = SUB_THRESHOLD_RANGE
    tx["sub_threshold_deposit_flag"] = (is_cash_deposit & (tx["amount"] >= low) & (tx["amount"] < high)).astype(int)
    return tx


def aggregate_transaction_features(tx):
    """Per-customer counts, amounts and ratios."""
    features = tx.groupby("customer_id").agg(
        total_transactions=("transaction_id", "count"),
        total_transaction_amount=("amount", "sum"),
        average_transaction_amount=("amount", "mean"),
        maximum_transaction_amount=("amount", "max"),
        transaction_amount_std=("amount", "std"),
        cash_transaction_count=("cash_flag", "sum"),
        cash_deposit_count=("cash_deposit_flag", "sum"),
        international_transaction_count=("international_flag", "sum"),
        international_transfer_count=("international_transfer_flag", "sum"),
        high_risk_country_transaction_count=("high_risk_country_flag", "sum"),
        high_value_transaction_count=("high_value_flag", "sum"),
        sub_threshold_deposit_count=("sub_threshold_deposit_flag", "sum"),
        unique_beneficiaries=("beneficiary_id", "nunique"),
    ).reset_index()
    for ratio, count in RATIO_FEATURES.items():
        features[ratio] = features[count] / features["total_transactions"].replace(0, np.nan)
    return features


def max_cash_deposits_in_window(tx, window=CASH_DEPOSIT_WINDOW):
    """Largest number of cash deposits any customer made within one rolling window (0 if none)."""
    deposits = (
        tx.loc[tx["cash_deposit_flag"] == 1, ["customer_id", "transaction_date"]]
        .sort_values(["customer_id", "transaction_date"])
        .assign(deposit=1.0)
        .set_index("transaction_date")
    )
    rolling_counts = deposits.groupby("customer_id")["deposit"].rolling(window).sum()
    per_customer = rolling_counts.groupby(level="customer_id").max()
    customers = tx["customer_id"].drop_duplicates().sort_values()
    return (
        per_customer.reindex(customers, fill_value=0.0)
        .rename("max_cash_deposits_7d")
        .rename_axis("customer_id")
        .reset_index()
    )


def customer_relative_features(tx):
    """Compare each transaction with the customer's own baseline, then aggregate per customer.

    Returns the per-customer features and the transactions with the
    transaction-level relative columns added.
    """
    baseline = tx.groupby("customer_id").agg(
        customer_avg_amount=("amount", "mean"),
        customer_median_amount=("amount", "median"),
        customer_std_amount=("amount", "std"),
    ).reset_index()
    baseline["customer_std_amount"] = baseline["customer_std_amount"].fillna(0)
    tx = tx.merge(baseline, on="customer_id", how="left")
    tx["amount_to_customer_avg"] = _safe_divide(tx["amount"], tx["customer_avg_amount"])
    tx["amount_to_customer_median"] = _safe_divide(tx["amount"], tx["customer_median_amount"])
    tx["transaction_amount_zscore"] = _safe_divide(tx["amount"] - tx["customer_avg_amount"], tx["customer_std_amount"])

    is_cash_deposit = tx["transaction_type"] == "Cash Deposit"
    cash_baseline = tx[is_cash_deposit].groupby("customer_id").agg(
        average_cash_deposit=("amount", "mean"),
        median_cash_deposit=("amount", "median"),
    ).reset_index()
    tx = tx.merge(cash_baseline, on="customer_id", how="left")
    for column, base in [("cash_deposit_to_customer_avg", "average_cash_deposit"),
                         ("cash_deposit_to_customer_median", "median_cash_deposit")]:
        tx[column] = _safe_divide(tx["amount"], tx[base]).where(is_cash_deposit, 0)

    tx["unusual_amount_flag"] = (tx["transaction_amount_zscore"] > UNUSUAL_ZSCORE).astype(int)
    tx["high_relative_amount_flag"] = (tx["amount_to_customer_avg"] > UNUSUAL_RELATIVE_AMOUNT).astype(int)
    tx["unusual_cash_deposit_flag"] = (is_cash_deposit & (tx["cash_deposit_to_customer_avg"] > UNUSUAL_RELATIVE_AMOUNT)).astype(int)

    relative = tx.groupby("customer_id").agg(
        max_transaction_zscore=("transaction_amount_zscore", "max"),
        max_amount_to_customer_avg=("amount_to_customer_avg", "max"),
        max_amount_to_customer_median=("amount_to_customer_median", "max"),
        unusual_transaction_count=("unusual_amount_flag", "sum"),
        high_relative_amount_count=("high_relative_amount_flag", "sum"),
        unusual_cash_deposit_count=("unusual_cash_deposit_flag", "sum"),
        max_cash_deposit_ratio=("cash_deposit_to_customer_avg", "max"),
    ).reset_index()
    return relative, tx


def build_customer_model_dataset(customers, transactions, geography):
    """One row per customer: profile, transaction features, relative features and, if labelled, the target.

    When transactions carry ``is_suspicious`` (training data), the target
    ``suspicious_customer`` is 1 if any of the customer's transactions is
    labelled. Unlabelled transactions (scoring) produce features only.
    Returns ``(model_df, enriched_transactions)``.
    """
    tx = enrich_transactions(transactions, geography)
    features = aggregate_transaction_features(tx).merge(max_cash_deposits_in_window(tx), on="customer_id", how="left")
    model = customers[PROFILE_COLUMNS].merge(features, on="customer_id", how="left")
    if "is_suspicious" in tx.columns:
        target = tx.groupby("customer_id")["is_suspicious"].max().rename(TARGET).reset_index()
        model = model.merge(target, on="customer_id", how="left")
    numeric = model.select_dtypes(include="number").columns
    model[numeric] = model[numeric].fillna(0)

    relative, tx = customer_relative_features(tx)
    model = model.merge(relative, on="customer_id", how="left")
    relative_columns = relative.columns.drop("customer_id")
    model[relative_columns] = model[relative_columns].fillna(0)
    return model, tx
