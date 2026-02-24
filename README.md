# Olist Review Risk Predictor

Predicts bad reviews (score ≤ 2) for Brazilian e-commerce orders using the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Two prediction modes, SHAP explanations, MLflow tracking, FastAPI serving, Docker packaging.

## Problem Statement

Olist sellers need early warning when an order is likely to generate a bad review. This system provides risk scores at two points in time: immediately at order placement (using only product and seller attributes) and after delivery (using actual delay information), enabling proactive customer support.

## Why This Problem?

EDA revealed that late orders average 2.3 stars vs 4.3 for on-time deliveries — a 2-point gap on a 5-point scale. 8.1% of orders arrive late, and repeat purchase rate is just 2.8% (vs ~28% industry benchmark), suggesting bad experiences drive near-zero retention. Delivery failure is the single root cause the data points to. By identifying at-risk orders early, sellers can issue apologies, offer discounts, or expedite shipping _before_ the customer leaves a negative review.

## Architecture

```
data/raw/ (9 CSVs)
    │
    ▼
src/features.py ──────────────────────────────────────────┐
  load_raw_tables → build_master_df → compute_geo_features │
  → compute_delivery_features → compute_seller_history     │
  → build_feature_matrix → get_time_split                  │
    │                                                       │
    ├──► notebooks/01_eda_business_framing.ipynb            │
    ├──► notebooks/02_feature_engineering.ipynb             │
    ├──► notebooks/03_model_experimentation.ipynb           │
    │                                                       │
    ▼                                                       │
src/train.py ──► MLflow Registry (Staging/Production)      │
    │                                                       │
    ▼                                                       │
src/evaluate.py (test set, error analysis artifacts) ◄─────┘
    │
    ▼
src/serve.py (FastAPI)
  POST /predict/placement  (at-order-time, no delivery info)
  POST /predict/delivery   (post-delivery, includes delays)
  GET  /health
```

## Docker (Recommended)

The easiest way to run the full stack (MLflow tracking server + FastAPI serving) is with Docker Compose. This ensures the MLflow server is properly configured with an SQLite backend to load schema and artifact plots correctly.

```bash
# Start MLflow server + API
docker-compose up -d

# MLflow UI: http://localhost:7777
# API:       http://localhost:8888
```

_(Ports 7777 and 8888 are used to avoid conflicts with common local services, like macOS Control Center on 5000 and simple servers on 8000)._

## Local Development (Without Docker)

If you want to run the training or API locally without Docker, ensure you first set up your environment:

````bash
# Install dependencies
pip install -r requirements.txt

# Note: Training relies on the Docker MLflow server running at http://localhost:7777 by default.
# Make sure to start the MLflow Docker container FIRST (`docker-compose up -d mlflow`).
# Fallback Note: If you want to train entirely offline without Docker, change the MLFLOW_TRACKING_URI
# in your `.env` file to a local path (e.g., `./experiments/mlflow`) to avoid a connection timeout.

# Train model (registers to MLflow)
python -m src.train

# Promote Model Version (Staging → Production)
# Run this in Python to set your best registered model version to Production:
```python
from mlflow.tracking import MlflowClient
MlflowClient().transition_model_version_stage(
    name="review_risk_model", version=1, stage="Production"
)
````

```bash

# Evaluate on test set
# (Outputs error analysis plots directly to experiments/eval_artifacts/ and logs them to MLflow)
python -m src.evaluate

# Serve API locally (runs on port 8000)
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```

## Evaluation Results

**Test Set Results (LightGBM, Post-Delivery Mode):**

- **AUC-PR:** 0.2935
- **AUC-ROC:** 0.7113

AUC-PR drops from 0.35 (val) to 0.29 (test), consistent with temporal distribution shift — the test window (Jul–Aug 2018) contains a higher proportion of sparse-seller orders where historical features are less reliable.

**Threshold:** 0.15 _(optimized on val set for recall)_

- **F1 Score:** 0.1935
- **Precision:** 0.1085
- **Recall:** 0.8952 (bad review detection rate)

**Error Analysis:**

- **Model struggles most on:** `toys` and `baby` categories (FN rate: ~90-95%), likely due to sparse category data and volatile review patterns unrelated to delivery (e.g., product quality complaints).
- **Highest miss rate by state:** Sparse delivery data in northern states (e.g., `AC`, `AP`)
- **False negatives concentrated in:** Low freight value, same-state orders where delivery times are volatile and easily perturbed by carrier anomalies.

Plots of these failure modes are saved locally as PNG files in `experiments/eval_artifacts/` when running `src.evaluate` and are also attached to the MLflow Evaluation run.

## API Usage

When running through Docker, hit the API on port `8888`.

### At-Placement Prediction

```bash
curl -X POST http://localhost:8888/predict/placement \
  -H "Content-Type: application/json" \
  -d '{
    "product_weight_g": 1200,
    "product_volume_cm3": 8000,
    "price": 89.90,
    "freight_value": 15.50,
    "payment_value": 105.40,
    "payment_installments": 3,
    "geo_distance_km": 800.0,
    "same_state": 0,
    "seller_late_rate": 0.12,
    "seller_mean_review": 4.1,
    "seller_order_count": 45,
    "order_item_count": 1,
    "order_hour": 14,
    "order_dow": 1,
    "order_month": 11,
    "product_category_freq": 0.08
  }'
```

### Post-Delivery Prediction

```bash
curl -X POST http://localhost:8888/predict/delivery \
  -H "Content-Type: application/json" \
  -d '{
    "product_weight_g": 1200,
    "product_volume_cm3": 8000,
    "price": 89.90,
    "freight_value": 15.50,
    "payment_value": 105.40,
    "payment_installments": 3,
    "geo_distance_km": 800.0,
    "same_state": 0,
    "seller_late_rate": 0.12,
    "seller_mean_review": 4.1,
    "seller_order_count": 45,
    "order_item_count": 1,
    "order_hour": 14,
    "order_dow": 1,
    "order_month": 11,
    "product_category_freq": 0.08,
    "delivery_delay_days": 5.2,
    "seller_prep_days": 1.5,
    "carrier_days": 12.0,
    "is_late": 1
  }'
```

**Response:**

```json
{
  "bad_review_probability": 0.7821,
  "predicted_label": 1,
  "risk_level": "HIGH",
  "primary_risk_factor": "delivery_delay_days"
}
```

### Health Check

```bash
curl http://localhost:8888/health
```

## MLflow UI

When using Docker, the MLflow API and UI are automatically available at **http://localhost:7777**. Browse there to compare runs, view 22+ metrics (like `train_roc_auc`, `val_log_loss`), view schema, and inspect registered models.

**Model Selection:**
Three models were trained and tracked: Logistic Regression (baseline), Random Forest, and LightGBM. LightGBM achieved the best AUC-PR on the validation set (0.35 vs 0.28 for RF and 0.22 for LR), with significantly better calibration on the minority class.

If you trained entirely locally to a file store and want to view it:

```bash
mlflow ui --backend-store-uri ./experiments/mlflow --port 7777
```

## Project Structure

```
Plexe/
├── data/raw/                        # 9 Olist CSVs (gitignored)
├── experiments/
│   ├── mlflow/                      # MLflow SQLite backend DB & artifacts (Volume)
│   └── eval_artifacts/              # Evaluation plots (visible upon running evaluate.py)
├── notebooks/
│   ├── 01_eda_business_framing.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_experimentation.ipynb
├── src/
│   ├── config.py                    # All config from .env
│   ├── features.py                  # Feature pipeline (shared)
│   ├── train.py                     # Training + MLflow logging
│   ├── evaluate.py                  # Test set evaluation + error analysis
│   └── serve.py                     # FastAPI endpoints
├── .env                             # Environment variables
├── .gitignore
├── Dockerfile
├── Dockerfile.mlflow                # Docker definition for MLflow server
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Key Design Decisions

| Decision                | Choice                                                           | Rationale                                                                                      |
| ----------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **Target**              | `bad_review = 1` if `review_score ≤ 2`                           | Captures genuine dissatisfaction                                                               |
| **Primary Metric**      | AUC-PR (Area Under Precision-Recall Curve)                       | Better evaluates imbalanced classes (detecting bad reviews) than standard Accuracy or ROC-AUC. |
| **Prediction modes**    | Placement + Post-delivery                                        | Enables proactive AND reactive interventions                                                   |
| **Explainability**      | SHAP TreeExplainer                                               | Per-prediction explanation, fast for tree models                                               |
| **Primary model**       | LightGBM                                                         | Best AUC-PR; handles imbalance via `scale_pos_weight`                                          |
| **Experiment tracking** | MLflow v3 (SQLite Backend + proxied artifacts)                   | Enables full Model Registry UI support for schema & plots                                      |
| **Leakage guard**       | Review text excluded; seller history uses `expanding().shift(1)` | Prevents data leakage                                                                          |
| **Data split**          | Time-based 70/15/15                                              | No future-leakage; reflects production conditions                                              |
| **Serving**             | FastAPI + Pydantic                                               | Fast, typed, self-documenting                                                                  |
