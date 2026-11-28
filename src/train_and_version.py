import json
import os
from datetime import datetime, timezone
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split

MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
DATA_PATH = os.getenv("DATA_PATH", "data/creditcard_sample.csv")
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Carga el golden dataset estratificado real de Kaggle."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset no encontrado en {path}")
    return pd.read_csv(path)


def train():
    df = load_data()
    feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = df[feature_cols]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_version": MODEL_VERSION,
        "dataset": DATA_PATH,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "samples_trained": len(X_train),
    }

    model_path = os.path.join(ARTIFACTS_DIR, f"model_{MODEL_VERSION}.pkl")
    metrics_path = os.path.join(ARTIFACTS_DIR, "metrics.json")

    joblib.dump(model, model_path)
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "model.pkl"))

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Modelo {MODEL_VERSION} guardado en {model_path}")
    print(f"Métricas: {json.dumps(metrics, indent=2)}")


if __name__ == "__main__":
    train()
