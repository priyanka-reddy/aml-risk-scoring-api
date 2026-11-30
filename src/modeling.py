"""Model definitions and training."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.preprocessing import build_preprocessor


def build_models(categorical_features, numerical_features):
    """Unfitted pipelines, keyed by model name. Each gets its own preprocessor."""
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor(categorical_features, numerical_features, scale_numeric=True)),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", build_preprocessor(categorical_features, numerical_features, scale_numeric=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_split=10, min_samples_leaf=5,
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
            )),
        ]),
    }


def train_models(data):
    """Fit every model on the training set of a :class:`~src.preprocessing.TrainTestData`."""
    models = build_models(data.categorical_features, data.numerical_features)
    for model in models.values():
        model.fit(data.X_train, data.y_train)
    return models
