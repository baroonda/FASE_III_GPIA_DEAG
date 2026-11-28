import json
import os
from fastapi.testclient import TestClient
from src.train_and_version import load_data, train
from src.app import app

client = TestClient(app)


def test_data_schema_and_quality():
    """Prueba de datos: verifica esquema PCA, ausencia de nulos y rangos válidos."""
    df = load_data()
    expected_cols = {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
    assert expected_cols.issubset(set(df.columns)), "Faltan columnas críticas en el dataset"
    assert df.isnull().sum().sum() == 0, "El dataset contiene valores nulos"
    assert (df["Amount"] >= 0).all(), "Existen montos negativos inválidos"
    assert set(df["Class"].unique()).issubset({0, 1}), "Etiquetas fuera de rango binario"


def test_training_and_quality_gate():
    """Prueba de modelo: entrena con datos reales y valida umbral mínimo (Quality Gate)."""
    train()
    assert os.path.exists("artifacts/model.pkl"), "No se generó el artefacto model.pkl"
    with open("artifacts/metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert metrics["pr_auc"] >= 0.70, f"PR-AUC insuficiente para producción: {metrics['pr_auc']}"


def test_api_health_and_prediction():
    """Prueba de código: valida endpoints /health y /predict."""
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"

    payload = {"Time": 1200.0, "Amount": 450.50, "V14": -3.5}
    resp_pred = client.post("/predict", json=payload)
    assert resp_pred.status_code == 200
    body = resp_pred.json()
    assert "fraud_probability" in body
    assert body["action"] in {"APPROVE", "BLOCK_AND_NOTIFY_RAG"}
