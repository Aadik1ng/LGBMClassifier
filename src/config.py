import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data/raw"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:7777")
MODEL_NAME = os.getenv("MODEL_NAME", "review_risk_model")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "olist-review-risk")
BAD_REVIEW_THRESHOLD = int(os.getenv("BAD_REVIEW_THRESHOLD", 2))
RISK_THRESHOLDS = {
    "HIGH": float(os.getenv("HIGH_RISK_THRESHOLD", 90.0)),
    "MEDIUM": float(os.getenv("MEDIUM_RISK_THRESHOLD", 70.0)),
}

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

FEATURE_COLS_PLACEMENT = [
    "product_weight_g",
    "product_volume_cm3",
    "price",
    "freight_value",
    "payment_value",
    "payment_installments",
    "seller_lat",
    "seller_lng",
    "customer_lat",
    "customer_lng",
    "geo_distance_km",
    "same_state",
    "seller_late_rate",
    "seller_mean_review",
    "seller_order_count",
    "order_item_count",
    "order_hour",
    "order_dow",
    "order_month",
    "product_category_freq",
]

FEATURE_COLS_DELIVERY = FEATURE_COLS_PLACEMENT + [
    "delivery_delay_days",
    "seller_prep_days",
    "carrier_days",
    "is_late",
]

TARGET_COL = "bad_review"
