"""Train/test split and preprocessing pipelines."""
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import NON_FEATURE_COLUMNS, SEED, TARGET, TEST_SIZE


@dataclass
class TrainTestData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    categorical_features: list
    numerical_features: list


def feature_matrix(model_df):
    """Model inputs: every column except identifiers, the target and scenario labels."""
    return model_df.drop(columns=NON_FEATURE_COLUMNS, errors="ignore")


def split_feature_types(X):
    """Numeric and boolean columns are numerical; everything else is categorical."""
    numerical = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numerical]
    return categorical, numerical


def prepare_train_test(model_df, test_size=TEST_SIZE, random_state=SEED):
    """Stratified customer-level train/test split."""
    df = model_df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    X = feature_matrix(df)
    y = df[TARGET]
    categorical, numerical = split_feature_types(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return TrainTestData(X_train, X_test, y_train, y_test, categorical, numerical)


def build_preprocessor(categorical_features, numerical_features, scale_numeric):
    """Median-impute (and optionally scale) numeric columns; impute and one-hot encode categoricals."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numerical_features),
        ("cat", Pipeline(categorical_steps), categorical_features),
    ])
