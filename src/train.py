import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from joblib import dump

PROC = os.path.join(os.path.dirname(__file__), "..", "datos", "procesado")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS, exist_ok=True)

def cargar_datos():
    x_train = pd.read_csv(os.path.join(PROC, "X_train.csv"))
    x_test  = pd.read_csv(os.path.join(PROC, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROC, "y_train.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(PROC, "y_test.csv")).squeeze()
    return x_train, x_test, y_train, y_test

def train_regresion(x_train, y_train):
    clf = LogisticRegression(max_iter=200, n_jobs=None)
    clf.fit(x_train,y_train)
    return clf

def train_randomf(x_train, y_train):
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(x_train,y_train)
    return clf

def evaluate(model, x_test, y_test, name):
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_test)[:,1]
        auc = roc_auc_score(y_test, proba)
    else:
        auc = np.nan
    y_pred = model.predict(x_test)
    reporte = classification_report(y_test, y_pred, digits=3)
    metric_txt = f"Model: {name}\nROC AUC: {auc}\n\n{reporte}"
    print(metric_txt)
    with open(os.path.join(MODELS, f"{name}_metrics.txt"), "w") as f:
        f.write(metric_txt)
    return auc

def main():
    X_train, X_test, y_train, y_test = cargar_datos()

    # Logistic Regression
    logreg = train_regresion(X_train, y_train)
    dump(logreg, os.path.join(MODELS, "logreg.joblib"))
    evaluate(logreg, X_test, y_test, "logreg")

    # Random Forest
    rf = train_randomf(X_train, y_train)
    dump(rf, os.path.join(MODELS, "random_forest.joblib"))
    evaluate(rf, X_test, y_test, "random_forest")


if __name__ == "__main__":
    main()
