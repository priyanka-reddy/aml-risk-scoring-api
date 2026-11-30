"""Feature importance for fitted pipelines."""
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import SEED


def model_feature_importance(model):
    """Coefficients (linear models) or impurity importances (tree models), largest first."""
    names = model.named_steps["preprocessor"].get_feature_names_out()
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        frame = pd.DataFrame({"feature": names, "coefficient": classifier.coef_[0]})
        frame["absolute_coefficient"] = frame["coefficient"].abs()
        return frame.sort_values("absolute_coefficient", ascending=False)
    return pd.DataFrame({"feature": names, "importance": classifier.feature_importances_}).sort_values(
        "importance", ascending=False
    )


def permutation_feature_importance(model, X_test, y_test, n_repeats=10):
    """Drop in PR-AUC when each input column is shuffled."""
    result = permutation_importance(
        model, X_test, y_test, scoring="average_precision", n_repeats=n_repeats, random_state=SEED, n_jobs=-1
    )
    return pd.DataFrame({
        "feature": X_test.columns,
        "importance": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance", ascending=False)
