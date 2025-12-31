from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI(title="Fraud Detection API", version="1.0")

model = joblib.load("fraud_model.joblib")

# Kaggle dataset columns are V1..V28, Amount, Time (30 features)
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(tx: Transaction, threshold: float = 0.5):
    x = np.array([[getattr(tx, f) for f in FEATURES]])
    proba = float(model.predict_proba(x)[0][1])
    label = int(proba >= threshold)
    return {"fraud_probability": proba, "fraud_label": label, "threshold": threshold}
