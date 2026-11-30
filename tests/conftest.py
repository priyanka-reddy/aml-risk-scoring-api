import pytest

from src.config import ProjectPaths
from src.data_generation import generate_alert_history, generate_customers, generate_transactions
from src.pipeline import run_pipeline

AS_OF = "2026-06-30"
E2E_CUSTOMERS = 800


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A small end-to-end pipeline run, shared by the modelling and API tests."""
    paths = ProjectPaths.from_root(root=tmp_path_factory.mktemp("project"))
    return paths, run_pipeline(n_customers=E2E_CUSTOMERS, paths=paths, seed=11, as_of_date=AS_OF)


@pytest.fixture(scope="session")
def customers():
    return generate_customers(500, seed=7, as_of_date=AS_OF)


@pytest.fixture(scope="session")
def transactions(customers):
    return generate_transactions(customers, seed=7, end_date=AS_OF)


@pytest.fixture(scope="session")
def alerts(customers, transactions):
    return generate_alert_history(customers, transactions, seed=7)
