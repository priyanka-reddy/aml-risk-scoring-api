"""Generate synthetic AML data, train the models and write all outputs."""
import argparse
import logging

from src.config import N_CUSTOMERS, SEED, ProjectPaths
from src.pipeline import run_pipeline


def main(n_customers=N_CUSTOMERS, data_dir=None, output_dir=None, seed=SEED, as_of_date=None):
    result = run_pipeline(
        n_customers,
        ProjectPaths.from_root(data_dir=data_dir, output_dir=output_dir),
        seed=seed,
        as_of_date=as_of_date,
    )
    data = result.data
    print("Pipeline completed.")
    print("Customers:", len(data.customers), "Transactions:", len(data.transactions), "Alerts:", len(data.alerts))
    print(result.comparison.round(4).to_string(index=False))
    print("Outputs saved under outputs/.")
    return result.model_df


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-customers", type=int, default=N_CUSTOMERS, help="Number of customers (default: 10000)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    parser.add_argument("--as-of-date", help="Last date of generated activity, YYYY-MM-DD (default: today)")
    parser.add_argument("--data-dir", help="Directory for raw/ and processed/ data (default: ./data)")
    parser.add_argument("--output-dir", help="Directory for models, metrics and predictions (default: ./outputs)")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    main(args.n_customers, args.data_dir, args.output_dir, args.seed, args.as_of_date)
