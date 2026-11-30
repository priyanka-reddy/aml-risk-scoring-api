"""Model evaluation at the default 0.5 decision threshold."""
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

SUMMARY_METRICS = ["accuracy", "precision", "recall", "f1_score", "pr_auc", "roc_auc"]


def evaluate_model(name, y_true, predictions, probabilities):
    """Summary metrics plus the classification report and confusion matrix."""
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1_score": f1_score(y_true, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "classification_report": classification_report(y_true, predictions, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def summary_row(evaluation):
    """The scalar metrics of an :func:`evaluate_model` result, for a comparison table."""
    return {key: evaluation[key] for key in ["model", *SUMMARY_METRICS]}
