"""IBM HR Attrition: leakage-free modelling + K-Means segmentation.
Dataset: IBM HR Analytics Employee Attrition (1,470 rows, public)."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, silhouette_score, confusion_matrix)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("hr.csv", encoding="utf-8-sig")
df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
y = (df["Attrition"] == "Yes").astype(int)
X = pd.get_dummies(df.drop(columns="Attrition"), drop_first=True).astype(float)
print("rows", len(df), "features", X.shape[1], "attrition rate %.1f%%" % (100*y.mean()))

# One split only; test set is never seen by SMOTE or tuning
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def pipe(model):
    return Pipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("m", model)])

models = {
 "Logistic Regression (baseline)": pipe(LogisticRegression(max_iter=5000)),
 "Decision Tree": GridSearchCV(pipe(DecisionTreeClassifier(random_state=SEED)),
      {"m__max_depth": [3,4,5,6,8], "m__min_samples_leaf": [5,10,20]}, scoring="f1", cv=cv),
 "SVM (RBF)": GridSearchCV(pipe(SVC(probability=True, random_state=SEED)),
      {"m__C": [0.5,1,5], "m__gamma": ["scale", 0.01]}, scoring="f1", cv=cv),
 "XGBoost": GridSearchCV(pipe(XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=2)),
      {"m__max_depth": [2,3,4], "m__n_estimators": [150,300], "m__learning_rate": [0.05,0.1]}, scoring="f1", cv=cv),
}
rows = []
fitted = {}
for name, m in models.items():
    m.fit(Xtr, ytr); fitted[name] = m
    p = m.predict(Xte); pr = m.predict_proba(Xte)[:,1]
    best = m.best_estimator_ if hasattr(m, "best_estimator_") else m
    cvauc = cross_val_score(best, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
    rows.append([name, accuracy_score(yte,p), precision_score(yte,p), recall_score(yte,p),
                 f1_score(yte,p), roc_auc_score(yte,pr), cvauc])
    if hasattr(m, "best_params_"): print(name, "best params:", m.best_params_)
res = pd.DataFrame(rows, columns=["Model","Accuracy","Precision","Recall","F1","ROC-AUC","CV AUC (train)"]).round(3)
print("\nTEST SET (294 employees, %d leavers)" % yte.sum()); print(res.to_string(index=False))
res.to_csv("model_results.csv", index=False)

best_name = res.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
print("\nconfusion matrix (best by AUC:", best_name, ")")
print(confusion_matrix(yte, fitted[best_name].predict(Xte)))

# Drivers from XGBoost
xgb = fitted["XGBoost"].best_estimator_.named_steps["m"]
imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
print("\nTop XGBoost drivers:"); print(imp.round(3).to_string())

# K-Means segmentation (unsupervised; attrition not used to form clusters)
Xs = StandardScaler().fit_transform(X)
sil = {k: silhouette_score(Xs, KMeans(k, n_init=10, random_state=SEED).fit_predict(Xs)) for k in range(2,7)}
print("\nsilhouette by k:", {k: round(v,3) for k,v in sil.items()})
k = 4
km = KMeans(k, n_init=10, random_state=SEED).fit(Xs)
df["Segment"] = km.labels_
prof = df.groupby("Segment").agg(n=("Age","size"), attrition=("Attrition", lambda s: (s=="Yes").mean()*100),
        age=("Age","mean"), income=("MonthlyIncome","mean"), years=("YearsAtCompany","mean"),
        overtime=("OverTime", lambda s: (s=="Yes").mean()*100), joblevel=("JobLevel","mean")).round(1)
print("\nK-Means (k=%d) segment profile:" % k); print(prof.to_string())
prof.to_csv("kmeans_segments.csv")
