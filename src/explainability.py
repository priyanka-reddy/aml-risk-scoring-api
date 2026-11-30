import pandas as pd
from sklearn.inspection import permutation_importance

def model_feature_importance(model,kind='tree'):
    pre=model.named_steps['preprocessor']; clf=model.named_steps['classifier']
    names=pre.get_feature_names_out()
    if kind=='linear':
        values=clf.coef_[0]; col='coefficient'
        frame=pd.DataFrame({'feature':names,col:values}); frame['absolute_coefficient']=frame[col].abs()
        return frame.sort_values('absolute_coefficient',ascending=False)
    return pd.DataFrame({'feature':names,'importance':clf.feature_importances_}).sort_values('importance',ascending=False)

def permutation_feature_importance(model,X_test,y_test,n_repeats=10):
    result=permutation_importance(model,X_test,y_test,scoring='average_precision',n_repeats=n_repeats,random_state=42,n_jobs=-1)
    return pd.DataFrame({'feature':X_test.columns,'importance':result.importances_mean,'importance_std':result.importances_std}).sort_values('importance',ascending=False)
