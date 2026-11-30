import pytest

from src.data_generation import generate_alert_history, generate_customers, generate_transactions

AS_OF = "2026-06-30"


@pytest.fixture(scope="session")
def customers():
    return generate_customers(500, seed=7, as_of_date=AS_OF)


@pytest.fixture(scope="session")
def transactions(customers):
    return generate_transactions(customers, seed=7, end_date=AS_OF)


@pytest.fixture(scope="session")
def alerts(customers, transactions):
    return generate_alert_history(customers, transactions, seed=7)
