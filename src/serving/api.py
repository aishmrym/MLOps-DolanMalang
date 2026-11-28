from functools import lru_cache

import mlflow
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
import time

from src.training.select_best import REGISTERED_MODEL_NAME
from src.training.train import FEATURE_COLUMNS

TRACKING_URI = "http://mlflow-server:5000"
MODEL_ALIAS = "staging"

app = FastAPI(
    title="Dolan Malang Inference API",
    description="API prediksi indeks kenyamanan Dolan Malang",
    version="1.0.0",
)


# Prometheus metrics
REQUEST_COUNT = Counter(
    "dolanmalang_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "dolanmalang_request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
)
PREDICTION_VALUE = Gauge(
    "dolanmalang_prediction_value",
    "Most recent model prediction",
)

@app.middleware("http")
async def observe_requests(request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        elapsed = time.perf_counter() - start_time
        REQUEST_COUNT.labels(
            request.method, request.url.path, status
        ).inc()
        REQUEST_LATENCY.labels(
            request.method, request.url.path
        ).observe(elapsed)

app.mount("/metrics", make_asgi_app())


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
        PREDICTION_VALUE.set(float(prediction[0]))
        return {
            "prediction": float(prediction[0]),
            "model_name": REGISTERED_MODEL_NAME,
            "alias": MODEL_ALIAS,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
