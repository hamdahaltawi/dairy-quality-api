# server.py
# ==== Dairy Quality Prediction API ====

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib, pandas as pd, numpy as np
import json, os

# ========== إعداد FastAPI ==========
app = FastAPI()

# السماح بالاتصال من أي فرونت (React/Vue/...الخ)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # تقدر تحددي دومين معين هنا بدل *
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== تحميل المودل ==========
clf = joblib.load("model.pkl")

# تحميل أعمدة التدريب (عشان نطابق الأعمدة بالضبط)
X_COLUMNS = None
if os.path.exists("x_columns.json"):
    X_COLUMNS = json.load(open("x_columns.json"))

# ========== دالة تجهيز الأعمدة المشتقة ==========
def ensure_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    base = ["Temperature_C","Pressure_Bar","FlowRate_Lmin",
            "Fat_Content_%","Protein_Content_%","pH_Level",
            "Energy_kWh","Downtime_min"]

    for c in base:
        if c in df.columns:
            if f"{c}_delta1" not in df:       df[f"{c}_delta1"] = 0.0
            if f"{c}_roll3_mean" not in df:   df[f"{c}_roll3_mean"] = df[c].astype(float)
            if f"{c}_roll3_std" not in df:    df[f"{c}_roll3_std"] = 0.0

    if {"FlowRate_Lmin","Pressure_Bar"}.issubset(df.columns):
        if "Flow_per_Bar" not in df:
            df["Flow_per_Bar"] = df["FlowRate_Lmin"] / df["Pressure_Bar"].replace(0, np.nan)
            df["Flow_per_Bar"] = df["Flow_per_Bar"].fillna(0)

    if {"Fat_Content_%","Protein_Content_%"}.issubset(df.columns):
        if "Fat_to_Protein" not in df:
            df["Fat_to_Protein"] = df["Fat_Content_%"] / df["Protein_Content_%"].replace(0, np.nan)
            df["Fat_to_Protein"] = df["Fat_to_Protein"].fillna(0)

    return df

# ========== مواءمة الأعمدة ==========
def align_columns(df: pd.DataFrame) -> pd.DataFrame:
    if X_COLUMNS is None:
        return df
    aligned = pd.DataFrame(columns=X_COLUMNS)
    for c in df.columns:
        if c in aligned.columns:
            aligned[c] = df[c]
    # عبي الناقص: أرقام = 0 ، نصوص = "UNK"
    for c in aligned.columns:
        if aligned[c].isna().all():
            aligned[c] = 0
    return aligned.fillna(0)

# ========== تعريف المدخلات ==========
class PredictItem(BaseModel):
    Line_ID: str | None = None
    Machine_ID: str | None = None
    Temperature_C: float | None = None
    Pressure_Bar: float | None = None
    FlowRate_Lmin: float | None = None
    Fat_Content_%: float | None = None
    Protein_Content_%: float | None = None
    pH_Level: float | None = None
    Energy_kWh: float | None = None
    Downtime_min: float | None = None

class PredictBatch(BaseModel):
    items: list[PredictItem]

# ========== Health Check ==========
@app.get("/health")
def health():
    return {"status": "ok"}

# ========== Endpoint للتنبؤ ==========
@app.post("/predict")
def predict(batch: PredictBatch):
    df = pd.DataFrame([i.model_dump() for i in batch.items])
    df = ensure_engineered_features(df)
    df = align_columns(df)

    probs = clf.predict_proba(df)[:,1].tolist()
    preds = (np.array(probs) >= 0.5).astype(int).tolist()

    return {"predictions": preds, "probabilities": probs}
