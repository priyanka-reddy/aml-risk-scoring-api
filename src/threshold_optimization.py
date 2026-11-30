import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve,precision_score,recall_score,f1_score,confusion_matrix,classification_report

def evaluate_thresholds(y_true,probabilities):
    precision,recall,thresholds=precision_recall_curve(y_true,probabilities)
    result=pd.DataFrame({'threshold':thresholds,'precision':precision[:-1],'recall':recall[:-1]})
    result['f1_score']=2*result.precision*result.recall/(result.precision+result.recall+1e-10)
    return result

def select_threshold(results,target_precision=0.60):
    eligible=results[results.precision>=target_precision]
    if eligible.empty: return results.loc[results.f1_score.idxmax()]
    return eligible.loc[eligible.recall.idxmax()]

def tune_thresholds(models,X_train,y_train,target_precision=0.60,random_state=42):
    X_fit,X_val,y_fit,y_val=train_test_split(X_train,y_train,test_size=.25,random_state=random_state,stratify=y_train)
    selected={}
    for name,model in models.items():
        temp=clone(model).fit(X_fit,y_fit)
        probs=temp.predict_proba(X_val)[:,1]
        table=evaluate_thresholds(y_val,probs)
        selected[name]={'threshold':float(select_threshold(table,target_precision).threshold),'validation_results':table}
    return selected

def threshold_report(y_true,probabilities,threshold):
    pred=(probabilities>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_true,pred,labels=[0,1]).ravel()
    return {'threshold':float(threshold),'true_positives':int(tp),'false_positives':int(fp),'true_negatives':int(tn),'false_negatives':int(fn),
            'precision':precision_score(y_true,pred,zero_division=0),'recall':recall_score(y_true,pred,zero_division=0),
            'f1_score':f1_score(y_true,pred,zero_division=0),'classification_report':classification_report(y_true,pred,zero_division=0,output_dict=True)}
