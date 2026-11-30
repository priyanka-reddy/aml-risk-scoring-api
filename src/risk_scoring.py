import pandas as pd

def score_customers(model,customer_model_df,threshold=0.5):
    """Return customer identifiers, model probabilities and threshold-based flags."""
    excluded=['customer_id','suspicious_customer','aml_scenario','scenario_id','is_suspicious']
    X=customer_model_df.drop(columns=excluded,errors='ignore')
    probabilities=model.predict_proba(X)[:,1]
    return pd.DataFrame({'customer_id':customer_model_df.customer_id.to_numpy(),
                         'suspicious_probability':probabilities,
                         'predicted_suspicious':(probabilities>=threshold).astype(int)})
