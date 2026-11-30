import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def prepare_train_test(model_df, test_size=0.20, random_state=42):
    df=model_df.dropna(subset=['suspicious_customer']).copy()
    df['suspicious_customer']=df['suspicious_customer'].astype(int)
    X=df.drop(columns=['customer_id','suspicious_customer','aml_scenario','scenario_id','is_suspicious'],errors='ignore')
    y=df['suspicious_customer']
    categorical=X.select_dtypes(include=['object','category']).columns.tolist()
    numerical=X.select_dtypes(include=['number','bool']).columns.tolist()
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)
    return X_train,X_test,y_train,y_test,categorical,numerical

def build_preprocessors(categorical_features,numerical_features):
    numeric_lr=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    numeric_rf=Pipeline([('imputer',SimpleImputer(strategy='median'))])
    categorical=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))])
    lr=ColumnTransformer([('num',numeric_lr,numerical_features),('cat',categorical,categorical_features)])
    rf=ColumnTransformer([('num',numeric_rf,numerical_features),('cat',categorical,categorical_features)])
    return lr,rf
