"""Decision-threshold selection and model selection from out-of-fold predictions."""
import pandas as pd
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import CV_FOLDS, SEED, TARGET_PRECISION


def evaluate_thresholds(y_true, probabilities):
    """Precision, recall and F1 at every candidate threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    result = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1]})
    result["f1_score"] = 2 * result["precision"] * result["recall"] / (result["precision"] + result["recall"] + 1e-10)
    return result


def select_threshold(results, target_precision=TARGET_PRECISION):
    """Highest-recall threshold that reaches ``target_precision``; best-F1 threshold if none does.

    Many thresholds often share the same recall; among those, the one with the
    highest precision is chosen, so no precision is given up without a recall gain.
    """
    eligible = results[results["precision"] >= target_precision]
    if eligible.empty:
        return results.loc[results["f1_score"].idxmax()]
    best_recall = eligible[eligible["recall"] == eligible["recall"].max()]
    return best_recall.loc[best_recall["precision"].idxmax()]


def out_of_fold_probabilities(model, X, y, n_splits=CV_FOLDS, random_state=SEED):
    """Each training customer's probability from a model that did not see that customer."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def tune_thresholds(models, X_train, y_train, target_precision=TARGET_PRECISION, n_splits=CV_FOLDS):
    """Pick each model's threshold from out-of-fold predictions over the whole training set.

    Using every training customer (instead of a single small validation split)
    makes the choice far less sensitive to which few positives happen to be held out.
    Returns ``{model_name: {"threshold", "cv_pr_auc", "validation_results"}}``.
    """
    selected = {}
    for name, model in models.items():
        probabilities = out_of_fold_probabilities(model, X_train, y_train, n_splits)
        table = evaluate_thresholds(y_train, probabilities)
        selected[name] = {
            "threshold": float(select_threshold(table, target_precision)["threshold"]),
            "cv_pr_auc": float(average_precision_score(y_train, probabilities)),
            "validation_results": table,
        }
    return selected


def select_serving_model(tuned):
    """Name of the model with the best cross-validated PR-AUC."""
    return max(tuned, key=lambda name: tuned[name]["cv_pr_auc"])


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
