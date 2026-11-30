from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_models(X_train,y_train,preprocessor_lr,preprocessor_rf):
    logistic=Pipeline([('preprocessor',preprocessor_lr),('classifier',LogisticRegression(class_weight='balanced',max_iter=2000,random_state=42))])
    forest=Pipeline([('preprocessor',preprocessor_rf),('classifier',RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_split=10,min_samples_leaf=5,class_weight='balanced_subsample',random_state=42,n_jobs=-1))])
    logistic.fit(X_train,y_train); forest.fit(X_train,y_train)
    return {'logistic_regression':logistic,'random_forest':forest}
