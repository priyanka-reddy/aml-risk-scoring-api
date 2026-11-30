"""Generate synthetic AML data, train the models and write all outputs."""
import argparse
import logging

from src.config import DEFAULT_AS_OF_DATE, N_CUSTOMERS, SEED, ProjectPaths
from src.pipeline import run_pipeline


def main(n_customers=N_CUSTOMERS, data_dir=None, output_dir=None, seed=SEED, as_of_date=DEFAULT_AS_OF_DATE):
    result = run_pipeline(
        n_customers,
        ProjectPaths.from_root(data_dir=data_dir, output_dir=output_dir),
        seed=seed,
        as_of_date=as_of_date,
    )
    data = result.data
    print("Pipeline completed.")
    print("Customers:", len(data.customers), "Transactions:", len(data.transactions), "Alerts:", len(data.alerts))
    print("Metrics at the default 0.5 threshold:")
    print(result.comparison.round(4).to_string(index=False))
    print("Metrics at the tuned threshold (target precision", result.selected_model["target_precision"], "):")
    for name, summary in result.threshold_summary.items():
        test = summary["test_metrics"]
        print(f"  {name}: threshold {summary['selected_threshold']:.3f}, CV PR-AUC {summary['cv_pr_auc']:.4f}, "
              f"test precision {test['precision']:.4f}, recall {test['recall']:.4f}")
    print("Serving model:", result.selected_model["model"])
    print("Outputs saved under outputs/.")
    return result.model_df


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-customers", type=int, default=N_CUSTOMERS, help="Number of customers (default: 10000)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    parser.add_argument("--as-of-date", default=DEFAULT_AS_OF_DATE,
                        help=f"Last date of generated activity, YYYY-MM-DD (default: {DEFAULT_AS_OF_DATE})")
    parser.add_argument("--data-dir", help="Directory for raw/ and processed/ data (default: ./data)")
    parser.add_argument("--output-dir", help="Directory for models, metrics and predictions (default: ./outputs)")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    main(args.n_customers, args.data_dir, args.output_dir, args.seed, args.as_of_date)
