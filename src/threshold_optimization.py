"""Decision-threshold selection on a validation split of the training data."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import SEED, TARGET_PRECISION, VALIDATION_SIZE


def evaluate_thresholds(y_true, probabilities):
    """Precision, recall and F1 at every candidate threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    result = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1]})
    result["f1_score"] = 2 * result["precision"] * result["recall"] / (result["precision"] + result["recall"] + 1e-10)
    return result


def select_threshold(results, target_precision=TARGET_PRECISION):
    """Highest-recall threshold that reaches ``target_precision``; best-F1 threshold if none does."""
    eligible = results[results["precision"] >= target_precision]
    if eligible.empty:
        return results.loc[results["f1_score"].idxmax()]
    return eligible.loc[eligible["recall"].idxmax()]


def tune_thresholds(models, X_train, y_train, target_precision=TARGET_PRECISION,
                    validation_size=VALIDATION_SIZE, random_state=SEED):
    """Refit a copy of each model on part of the training data and pick its threshold on the rest.

    Returns ``{model_name: {"threshold": float, "validation_results": DataFrame}}``.
    """
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=validation_size, random_state=random_state, stratify=y_train
    )
    selected = {}
    for name, model in models.items():
        probabilities = clone(model).fit(X_fit, y_fit).predict_proba(X_val)[:, 1]
        table = evaluate_thresholds(y_val, probabilities)
        selected[name] = {
            "threshold": float(select_threshold(table, target_precision)["threshold"]),
            "validation_results": table,
        }
    return selected


def threshold_report(y_true, probabilities, threshold):
    """Confusion counts and metrics when flagging ``probability >= threshold``."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1_score": f1_score(y_true, predictions, zero_division=0),
        "classification_report": classification_report(y_true, predictions, zero_division=0, output_dict=True),
    }
