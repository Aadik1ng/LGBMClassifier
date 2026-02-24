import pandas as pd
import numpy as np
from pathlib import Path
from haversine import haversine, Unit
from src import config


def load_raw_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read all 9 CSVs into a dict keyed by logical name."""
    data_dir = Path(data_dir)
    return {name: pd.read_csv(data_dir / filename) for name, filename in config.RAW_FILES.items()}


def build_master_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join orders → items → products → sellers → customers → reviews. Parse timestamps."""
    orders = tables["orders"].copy()
    items = tables["order_items"].copy()
    reviews = tables["order_reviews"].copy()
    products = tables["products"].copy()
    sellers = tables["sellers"].copy()
    customers = tables["customers"].copy()
    payments = tables["order_payments"].copy()
    cat_trans = tables["category_translation"].copy()

    # Aggregate items per order
    items_agg = items.groupby("order_id").agg(
        price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        order_item_count=("order_item_id", "count"),
        product_id=("product_id", "first"),
        seller_id=("seller_id", "first"),
    ).reset_index()

    # Aggregate payments per order
    payments_agg = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
    ).reset_index()

    # Translate product categories
    products = products.merge(cat_trans, on="product_category_name", how="left")
    products["product_volume_cm3"] = (
        products["product_length_cm"] * products["product_width_cm"] * products["product_height_cm"]
    )

    # Take one review per order (first by review_creation_date)
    reviews_dedup = (
        reviews.sort_values("review_creation_date")
        .groupby("order_id")
        .first()
        .reset_index()[["order_id", "review_score"]]
    )

    # Parse timestamps
    ts_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in ts_cols:
        orders[col] = pd.to_datetime(orders[col])

    # Sequential left joins
    df = (
        orders
        .merge(items_agg, on="order_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(products[["product_id", "product_category_name_english", "product_weight_g", "product_volume_cm3"]], on="product_id", how="left")
        .merge(sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
        .merge(customers[["customer_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id", how="left")
        .merge(reviews_dedup, on="order_id", how="left")
    )

    # Target: bad review
    df[config.TARGET_COL] = (df["review_score"] <= config.BAD_REVIEW_THRESHOLD).astype(int)

    # Temporal features
    df["order_hour"] = df["order_purchase_timestamp"].dt.hour
    df["order_dow"] = df["order_purchase_timestamp"].dt.dayofweek
    df["order_month"] = df["order_purchase_timestamp"].dt.month

    return df


def compute_geo_features(df: pd.DataFrame, geo_df: pd.DataFrame) -> pd.DataFrame:
    """Add median lat/lng per zip, haversine distance, same_state flag."""
    geo_median = (
        geo_df.groupby("geolocation_zip_code_prefix")
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
        .reset_index()
    )

    df = df.merge(
        geo_median.rename(columns={"geolocation_zip_code_prefix": "seller_zip_code_prefix",
                                   "lat": "seller_lat", "lng": "seller_lng"}),
        on="seller_zip_code_prefix", how="left"
    )
    df = df.merge(
        geo_median.rename(columns={"geolocation_zip_code_prefix": "customer_zip_code_prefix",
                                   "lat": "customer_lat", "lng": "customer_lng"}),
        on="customer_zip_code_prefix", how="left"
    )

    def _haversine_row(row):
        if pd.isna(row["seller_lat"]) or pd.isna(row["customer_lat"]):
            return np.nan
        return haversine(
            (row["seller_lat"], row["seller_lng"]),
            (row["customer_lat"], row["customer_lng"]),
            unit=Unit.KILOMETERS,
        )

    df["geo_distance_km"] = df.apply(_haversine_row, axis=1)
    df["same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)
    return df


def compute_delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add delivery_delay_days, seller_prep_days, carrier_days, is_late."""
    df = df.copy()
    df["delivery_delay_days"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400

    df["seller_prep_days"] = (
        df["order_delivered_carrier_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 86400

    df["carrier_days"] = (
        df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]
    ).dt.total_seconds() / 86400

    df["is_late"] = (df["delivery_delay_days"] > 0).astype(int)
    return df


def compute_seller_history(df: pd.DataFrame) -> pd.DataFrame:
    """Time-aware rolling seller aggregates (expanding, shift by 1 to avoid leakage)."""
    df = df.sort_values("order_purchase_timestamp").copy()

    # Binary late flag needed for history
    df["_is_late_hist"] = (df["delivery_delay_days"] > 0).astype(float) if "delivery_delay_days" in df.columns else np.nan

    def _expanding_shifted(group, col, agg_fn):
        result = group[col].expanding().agg(agg_fn).shift(1)
        return result

    seller_groups = df.groupby("seller_id")

    df["seller_late_rate"] = seller_groups.apply(
        lambda g: _expanding_shifted(g, "_is_late_hist", "mean")
    ).reset_index(level=0, drop=True)

    df["seller_mean_review"] = seller_groups.apply(
        lambda g: _expanding_shifted(g, "review_score", "mean")
    ).reset_index(level=0, drop=True)

    df["seller_order_count"] = seller_groups.apply(
        lambda g: g["order_id"].expanding().count().shift(1)
    ).reset_index(level=0, drop=True)

    df.drop(columns=["_is_late_hist"], inplace=True)
    return df


def build_feature_matrix(df: pd.DataFrame, mode: str = "delivery") -> tuple[pd.DataFrame, pd.Series]:
    """Category frequency encoding, null fill, column selection per mode."""
    df = df.copy()

    # Only use delivered orders with review scores for training
    mask = df["review_score"].notna() & (df["order_status"] == "delivered")
    df = df[mask].copy()

    # Category frequency encoding
    cat_freq = df["product_category_name_english"].value_counts(normalize=True)
    df["product_category_freq"] = df["product_category_name_english"].map(cat_freq).fillna(0)

    feature_cols = (
        config.FEATURE_COLS_DELIVERY if mode == "delivery" else config.FEATURE_COLS_PLACEMENT
    )

    # Fill nulls with median for numeric columns
    X = df[feature_cols].copy()
    for col in X.columns:
        if X[col].dtype in [np.float64, np.int64, float, int]:
            X[col] = X[col].fillna(X[col].median())

    y = df[config.TARGET_COL]
    return X, y


def get_time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by order_purchase_timestamp, 70/15/15 split by date cutoffs."""
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]
