"""Score customers with a fitted model."""
import pandas as pd

from src.preprocessing import feature_matrix


def score_customers(model, customer_model_df, threshold=0.5):
    """Customer IDs with suspicious-activity probabilities and ``probability >= threshold`` flags."""
    probabilities = model.predict_proba(feature_matrix(customer_model_df))[:, 1]
    return pd.DataFrame({
        "customer_id": customer_model_df["customer_id"].to_numpy(),
        "suspicious_probability": probabilities,
        "predicted_suspicious": (probabilities >= threshold).astype(int),
    })
