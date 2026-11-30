from pathlib import Path
import json
import joblib
import pandas as pd
from src.data_generation import generate_customers,generate_transactions,generate_geography_risk,generate_alert_history
from src.scenario_generation import apply_aml_scenarios
from src.feature_engineering import build_customer_model_dataset
from src.preprocessing import prepare_train_test,build_preprocessors
from src.modeling import train_models
from src.evaluation import evaluate_model
from src.threshold_optimization import tune_thresholds,threshold_report
from src.explainability import model_feature_importance,permutation_feature_importance

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'raw'; PROCESSED=ROOT/'data'/'processed'; OUT=ROOT/'outputs'
for p in [RAW,PROCESSED,OUT/'models',OUT/'metrics',OUT/'predictions']: p.mkdir(parents=True,exist_ok=True)

def main(n_customers=10000):
    customers=generate_customers(n_customers)
    transactions=generate_transactions(customers)
    geography=generate_geography_risk()
    alerts=generate_alert_history(customers,transactions)
    transactions=apply_aml_scenarios(customers,transactions)
    model_df,transactions_enriched=build_customer_model_dataset(customers,transactions,geography)
    customers.to_csv(RAW/'customer_master.csv',index=False)
    transactions.to_csv(RAW/'transactions.csv',index=False)
    geography.to_csv(RAW/'geography_risk.csv',index=False)
    alerts.to_csv(RAW/'alert_history.csv',index=False)
    model_df.to_csv(PROCESSED/'aml_customer_model_dataset.csv',index=False)
    X_train,X_test,y_train,y_test,categorical,numerical=prepare_train_test(model_df)
    pre_lr,pre_rf=build_preprocessors(categorical,numerical)
    models=train_models(X_train,y_train,pre_lr,pre_rf)
    metrics=[]; probabilities={}
    for name,model in models.items():
        pred=model.predict(X_test); prob=model.predict_proba(X_test)[:,1]; probabilities[name]=prob
        row=evaluate_model(name,y_test,pred,prob)
        metrics.append({k:v for k,v in row.items() if k not in ['classification_report','confusion_matrix']})
        joblib.dump(model,OUT/'models'/f'{name}.joblib')
    threshold_results=tune_thresholds(models,X_train,y_train,target_precision=.60)
    threshold_summary={}
    for name,model in models.items():
        threshold=threshold_results[name]['threshold']
        report=threshold_report(y_test,probabilities[name],threshold)
        threshold_summary[name]={'selected_threshold':threshold,'test_metrics':report}
        scored=pd.DataFrame({'customer_id':model_df.loc[X_test.index,'customer_id'].values,'actual':y_test.values,
                             'probability':probabilities[name],'predicted':(probabilities[name]>=threshold).astype(int)})
        scored.to_csv(OUT/'predictions'/f'{name}_test_predictions.csv',index=False)
        threshold_results[name]['validation_results'].to_csv(OUT/'metrics'/f'{name}_threshold_validation.csv',index=False)
        model_feature_importance(model,'linear' if name=='logistic_regression' else 'tree').to_csv(OUT/'metrics'/f'{name}_feature_importance.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'metrics'/'model_comparison.csv',index=False)
    with open(OUT/'metrics'/'threshold_summary.json','w') as f: json.dump(threshold_summary,f,indent=2,default=float)
    print('Pipeline completed.')
    print('Customers:',len(customers),'Transactions:',len(transactions),'Alerts:',len(alerts))
    print(pd.DataFrame(metrics).round(4).to_string(index=False))
    print('Outputs saved under outputs/.')
    return model_df

if __name__=='__main__': main()
