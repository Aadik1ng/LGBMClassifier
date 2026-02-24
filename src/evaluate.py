import mlflow
import mlflow.pyfunc
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, ConfusionMatrixDisplay, PrecisionRecallDisplay,
)

from src import config, features


def _load_test_data():
    tables = features.load_raw_tables(config.DATA_DIR)
    df = features.build_master_df(tables)
    df = features.compute_geo_features(df, tables["geolocation"])
    df = features.compute_delivery_features(df)
    df = features.compute_seller_history(df)
    _, _, test_df = features.get_time_split(df)
    X_test, y_test = features.build_feature_matrix(test_df, mode="delivery")
    return X_test, y_test, test_df.loc[X_test.index] if len(test_df) == len(X_test) else test_df


def _seller_tier(order_count):
    if order_count <= 10:
        return "low"
    elif order_count <= 100:
        return "mid"
    return "high"


def main():
    artifacts_dir = Path("experiments/eval_artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

    # Load model from registry (Production)
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/Production")

    X_test, y_test, test_meta = _load_test_data()

    # Predict — pyfunc wraps LightGBM, use .predict() which returns probabilities for classifiers
    # Unwrap to get probabilities
    sk_model = model._model_impl.sklearn_model
    y_prob = sk_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Overall metrics
    overall = {
        "test_auc_pr": average_precision_score(y_test, y_prob),
        "test_auc_roc": roc_auc_score(y_test, y_prob),
        "test_f1": f1_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_recall": recall_score(y_test, y_pred, zero_division=0),
    }
    print("Overall Test Metrics:")
    for k, v in overall.items():
        print(f"  {k}: {v:.4f}")

    # Log to MLflow
    with mlflow.start_run(run_name="evaluate-test-set"):
        mlflow.log_metrics(overall)

        # 1. Confusion matrix
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        ax.set_title("Confusion Matrix (Test Set)")
        path = artifacts_dir / "test_confusion_matrix.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)

        # 2. PR curve with operating threshold annotated
        fig, ax = plt.subplots(figsize=(7, 5))
        PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax)
        # Annotate threshold=0.5
        from sklearn.metrics import precision_recall_curve
        prec, rec, thresholds = precision_recall_curve(y_test, y_prob)
        idx = np.argmin(np.abs(thresholds - 0.5))
        ax.plot(rec[idx], prec[idx], "ro", markersize=10, label="threshold=0.5")
        ax.legend()
        ax.set_title("Precision-Recall Curve (Test Set)")
        path = artifacts_dir / "test_pr_curve.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)

        # Need meta columns aligned with X_test index
        eval_df = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred, "y_prob": y_prob}, index=y_test.index)

        # 3. FN rate by product category
        if "product_category_name_english" in test_meta.columns:
            eval_df["category"] = test_meta["product_category_name_english"].values[:len(eval_df)]
            fn_by_cat = (
                eval_df[eval_df["y_true"] == 1]
                .groupby("category")
                .apply(lambda g: (g["y_pred"] == 0).mean())
                .sort_values(ascending=False)
                .head(15)
            )
            fig, ax = plt.subplots(figsize=(9, 6))
            fn_by_cat[::-1].plot(kind="barh", ax=ax, color="coral")
            ax.set_title("False Negative Rate by Product Category (Top 15)")
            ax.set_xlabel("FN Rate")
            path = artifacts_dir / "fn_by_category.png"
            fig.savefig(path, dpi=100, bbox_inches="tight")
            plt.close(fig)

        # 4. FN rate by customer state
        if "customer_state" in test_meta.columns:
            eval_df["state"] = test_meta["customer_state"].values[:len(eval_df)]
            fn_by_state = (
                eval_df[eval_df["y_true"] == 1]
                .groupby("state")
                .apply(lambda g: (g["y_pred"] == 0).mean())
                .sort_values(ascending=False)
            )
            fig, ax = plt.subplots(figsize=(12, 4))
            fn_by_state.plot(kind="bar", ax=ax, color="steelblue")
            ax.set_title("False Negative Rate by Customer State")
            ax.set_ylabel("FN Rate")
            path = artifacts_dir / "fn_by_state.png"
            fig.savefig(path, dpi=100, bbox_inches="tight")
            plt.close(fig)

        # 5. FN rate by seller tier
        if "seller_order_count" in X_test.columns:
            eval_df["seller_tier"] = X_test["seller_order_count"].apply(_seller_tier).values
            fn_by_tier = (
                eval_df[eval_df["y_true"] == 1]
                .groupby("seller_tier")
                .apply(lambda g: (g["y_pred"] == 0).mean())
            )
            fig, ax = plt.subplots(figsize=(5, 4))
            fn_by_tier.plot(kind="bar", ax=ax, color="purple")
            ax.set_title("False Negative Rate by Seller Tier")
            ax.set_ylabel("FN Rate")
            path = artifacts_dir / "fn_by_seller_tier.png"
            fig.savefig(path, dpi=100, bbox_inches="tight")
            plt.close(fig)

        mlflow.log_artifacts(str(artifacts_dir))
        print(f"Evaluation artifacts logged to {artifacts_dir}")


if __name__ == "__main__":
    main()
