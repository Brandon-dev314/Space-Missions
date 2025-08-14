import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

RAW = os.path.join(os.path.dirname(__file__), "..", "datos", "Space_Corrected.csv")
PROC = os.path.join(os.path.dirname(__file__), "..", "datos", "procesado")
os.makedirs(PROC, exist_ok=True)

def infer_success(status_series):
    """Convierte una serie de estatus en 1=éxito, 0=fracaso, NaN=otro."""
    s = status_series.astype(str).str.lower()

    def map_success(x):
        if "success" in x and "partial" not in x:
            return 1
        if "fail" in x or "prelaunch" in x or "partial" in x:
            return 0
        return np.nan

    return s.map(map_success)

def main():
    df = pd.read_csv(RAW)
    df.columns = [c.strip() for c in df.columns]
    status_col = None
    for c in df.columns:
        cl = c.lower()
        if "status" in cl and "mission" in cl:
            status_col = c
            break
    if status_col is None:
        raise ValueError("No se encontró columna tipo 'Status Mission'.")
    y = infer_success(df[status_col])
    mask = y.notna()
    df = df.loc[mask].copy()
    y = y.loc[mask].astype(int)
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and c != status_col]
    low_card = [c for c in cat_cols if df[c]. nunique(dropna=True) <=30]
    x= df[num_cols + low_card].copy()
    
    for c in num_cols:
        x[c] = x[c].fillna(x[c].median())
    for c in low_card:
        mode = x[c].mode(dropna=True)
        if len(mode) > 0:
            x[c] = x[c].fillna(mode.iloc[0])
        else:
            x[c] = x[c].fillna("unknown")
    x = pd.get_dummies(x, columns= low_card, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    X_train.to_csv(os.path.join(PROC, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROC, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROC, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROC, "y_test.csv"), index=False)

    print("Se guardo en la carpeta procesado")
    
if __name__ == "__main__":
    main()