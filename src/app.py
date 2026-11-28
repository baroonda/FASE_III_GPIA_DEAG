import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")

app = FastAPI(title="API Detección de Fraude Bancario", version=MODEL_VERSION)


class Transaction(BaseModel):
    Time: float = Field(..., ge=0)
    Amount: float = Field(..., ge=0)
    V1: float = 0.0; V2: float = 0.0; V3: float = 0.0; V4: float = 0.0
    V5: float = 0.0; V6: float = 0.0; V7: float = 0.0; V8: float = 0.0
    V9: float = 0.0; V10: float = 0.0; V11: float = 0.0; V12: float = 0.0
    V13: float = 0.0; V14: float = 0.0; V15: float = 0.0; V16: float = 0.0
    V17: float = 0.0; V18: float = 0.0; V19: float = 0.0; V20: float = 0.0
    V21: float = 0.0; V22: float = 0.0; V23: float = 0.0; V24: float = 0.0
    V25: float = 0.0; V26: float = 0.0; V27: float = 0.0; V28: float = 0.0


def get_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Modelo no encontrado en {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(tx: Transaction):
    try:
        model = get_model()
        feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        row = pd.DataFrame([tx.model_dump()])[feature_cols]
        prob = float(model.predict_proba(row)[0][1])
        is_fraud = bool(prob >= 0.5)
        return {
            "fraud_probability": round(prob, 4),
            "is_fraud": is_fraud,
            "model_version": MODEL_VERSION,
            "action": "BLOCK_AND_NOTIFY_RAG" if is_fraud else "APPROVE",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
