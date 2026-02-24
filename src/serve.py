from datetime import datetime
from typing import Optional
import json
import bisect

import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

from src import config


# ── Pydantic request models ────────────────────────────────────────────────────

class PlacementFeatures(BaseModel):
    product_weight_g: float
    product_volume_cm3: float
    price: float
    freight_value: float
    payment_value: float
    payment_installments: int
    seller_lat: Optional[float] = None
    seller_lng: Optional[float] = None
    customer_lat: Optional[float] = None
    customer_lng: Optional[float] = None
    geo_distance_km: Optional[float] = None
    same_state: int
    seller_late_rate: Optional[float] = None
    seller_mean_review: Optional[float] = None
    seller_order_count: Optional[float] = None
    order_item_count: int
    order_hour: int
    order_dow: int
    order_month: int
    product_category_freq: float


class DeliveryFeatures(PlacementFeatures):
    delivery_delay_days: float
    seller_prep_days: float
    carrier_days: float
    is_late: int


# ── App & lifecycle ────────────────────────────────────────────────────────────

app = FastAPI(title="Olist Review Risk Predictor", version="1.0.0")


@app.on_event("startup")
def load_model():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    pyfunc_model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/Production")
    sk_model = pyfunc_model._model_impl.sklearn_model
    app.state.model = sk_model
    
    # Extract base LGBM estimator from CalibratedClassifierCV wrapper for SHAP
    base_estimator = sk_model.calibrated_classifiers_[0].estimator
    app.state.explainer = shap.TreeExplainer(base_estimator)

    # Download validation probabilities to map current probability to a percentile
    run_id = pyfunc_model.metadata.run_id
    client = MlflowClient()
    local_path = client.download_artifacts(run_id, "val_probs.json")
    with open(local_path, "r") as f:
        app.state.val_probs = json.load(f)


# ── Helpers ────────────────────────────────────────────────────────────────────

def classify_risk(percentile: int) -> str:
    if percentile >= config.RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    if percentile >= config.RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def _predict(model, explainer, feature_dict: dict, feature_cols: list) -> dict:
    X = pd.DataFrame([feature_dict])[feature_cols].fillna(0)
    prob = float(model.predict_proba(X)[0, 1])
    
    # Map probability to percentile using historical val_probs
    idx = bisect.bisect_right(app.state.val_probs, prob)
    percentile = int(round((idx / len(app.state.val_probs)) * 100))
    
    shap_vals = explainer.shap_values(X)
    # shap_values returns list [class0, class1] for binary classifiers
    class1_shap = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    top_idx = int(np.argmax(np.abs(class1_shap)))
    
    return {
        "risk_percentile": percentile,
        "predicted_label": int(prob >= 0.5),
        "risk_level": classify_risk(percentile),
        "primary_risk_factor": feature_cols[top_idx],
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict/delivery")
def predict_delivery(req: DeliveryFeatures):
    return _predict(
        app.state.model,
        app.state.explainer,
        req.model_dump(),
        config.FEATURE_COLS_DELIVERY,
    )


@app.post("/predict/placement")
def predict_placement(req: PlacementFeatures):
    req_dict = req.model_dump()
    # Pad post-checkout features with baseline (0 delay) to satisfy the unified 24-feature model
    req_dict["delivery_delay_days"] = 0.0
    req_dict["seller_prep_days"] = 0.0
    req_dict["carrier_days"] = 0.0
    req_dict["is_late"] = 0
    
    return _predict(
        app.state.model,
        app.state.explainer,
        req_dict,
        config.FEATURE_COLS_DELIVERY,
    )


@app.get("/health")
def health():
    return {
        "model": config.MODEL_NAME,
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
    }
