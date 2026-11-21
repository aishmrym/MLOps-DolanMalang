from functools import lru_cache

import mlflow
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.training.select_best import REGISTERED_MODEL_NAME
from src.training.train import FEATURE_COLUMNS

TRACKING_URI = "http://mlflow-server:5000"
MODEL_ALIAS = "staging"

app = FastAPI(
    title="Dolan Malang Inference API",
    description="API prediksi indeks kenyamanan Dolan Malang",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    features: dict[str, float]


@lru_cache(maxsize=1)
def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    return mlflow.pyfunc.load_model(model_uri)


@app.get("/health")
def health():
    try:
        response = requests.get(f"{TRACKING_URI}/health", timeout=5)
        response.raise_for_status()
        return {
            "status": "healthy",
            "mlflow_server": "connected",
        }
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"MLflow server tidak dapat diakses: {exc}",
        )


@app.get("/model")
def model_info():
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        version = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME, MODEL_ALIAS
        )
        load_model()
        return {
            "model_name": REGISTERED_MODEL_NAME,
            "version": version.version,
            "alias": MODEL_ALIAS,
            "status": "loaded",
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict")
def predict(request: PredictionRequest):
    missing = [col for col in FEATURE_COLUMNS if col not in request.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing},
        )

    try:
        data = pd.DataFrame(
            [[request.features[col] for col in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )
        prediction = load_model().predict(data)
        return {
            "prediction": float(prediction[0]),
            "model_name": REGISTERED_MODEL_NAME,
            "alias": MODEL_ALIAS,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
