import os
import mlflow
import mlflow.lightgbm
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    average_precision_score, f1_score, accuracy_score, precision_score,
    recall_score, roc_auc_score, log_loss, ConfusionMatrixDisplay,
    PrecisionRecallDisplay, RocCurveDisplay, classification_report,
)
from mlflow.models import infer_signature, Model
from mlflow.tracking import MlflowClient

from src import config, features


def save_and_log_plots(y_true, y_prob, run_id: str):
    artifacts_dir = Path("experiments/eval_artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, (y_prob >= 0.5).astype(int), ax=ax)
    ax.set_title("Confusion Matrix (val, threshold=0.5)")
    path = artifacts_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))

    # PR curve
    fig, ax = plt.subplots(figsize=(6, 4))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title("Precision-Recall Curve (val)")
    path = artifacts_dir / "pr_curve.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))

    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 4))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title("ROC Curve (val)")
    path = artifacts_dir / "roc_curve.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))

    # Feature importance
    fig, ax = plt.subplots(figsize=(8, 6))
    lgb.plot_importance(model_global, max_num_features=20, importance_type="gain", ax=ax)
    ax.set_title("Feature Importance (gain)")
    path = artifacts_dir / "feature_importance.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))

    # Save classification report as text artifact
    report = classification_report(y_true, (y_prob >= 0.5).astype(int),
                                    target_names=["good_review", "bad_review"])
    path = artifacts_dir / "classification_report.txt"
    path.write_text(report)
    mlflow.log_artifact(str(path))


# Global ref so plot helper can access the trained model for feature importance
model_global = None


def compute_metrics(y_true, y_prob, prefix: str) -> dict:
    """Compute a full suite of classification metrics."""
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y_true, y_pred, zero_division=0),
        f"{prefix}_auc_pr": average_precision_score(y_true, y_prob),
        f"{prefix}_roc_auc": roc_auc_score(y_true, y_prob),
        f"{prefix}_log_loss": log_loss(y_true, y_prob),
    }


def main():
    global model_global

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    # Build full pipeline
    tables = features.load_raw_tables(config.DATA_DIR)
    df = features.build_master_df(tables)
    df = features.compute_geo_features(df, tables["geolocation"])
    df = features.compute_delivery_features(df)
    df = features.compute_seller_history(df)

    train_df, val_df, _ = features.get_time_split(df)

    X_train, y_train = features.build_feature_matrix(train_df, mode="delivery")
    X_val, y_val = features.build_feature_matrix(val_df, mode="delivery")

    mlflow.lightgbm.autolog(log_models=False)

    with mlflow.start_run(run_name="lgbm-delivery"):
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )
        model_global = model

        from sklearn.calibration import CalibratedClassifierCV
        calibrated_model = CalibratedClassifierCV(model, cv="prefit", method="isotonic")
        calibrated_model.fit(X_val, y_val)

        # ── Metrics on training set ──
        y_train_prob = calibrated_model.predict_proba(X_train)[:, 1]
        mlflow.log_metrics(compute_metrics(y_train, y_train_prob, prefix="train"))

        # ── Metrics on validation set ──
        y_prob = calibrated_model.predict_proba(X_val)[:, 1]
        mlflow.log_metrics(compute_metrics(y_val, y_prob, prefix="val"))

        import json
        with open("experiments/eval_artifacts/val_probs.json", "w") as f:
            json.dump(np.sort(y_prob).round(5).tolist(), f)
        mlflow.log_artifact("experiments/eval_artifacts/val_probs.json")

        # ── Extra dataset stats ──
        mlflow.log_metrics({
            "train_size": len(y_train),
            "val_size": len(y_val),
            "train_positive_rate": float(y_train.mean()),
            "val_positive_rate": float(y_val.mean()),
            "n_features": X_train.shape[1],
        })

        # ── Log model with explicit signature ──
        # Cast integer columns to float so the signature is clean
        int_cols = X_val.select_dtypes(include=["int", "int32", "int64"]).columns
        if len(int_cols) > 0:
            X_val[int_cols] = X_val[int_cols].astype(float)

        signature = infer_signature(X_val, calibrated_model.predict(X_val))
        model_info = mlflow.sklearn.log_model(calibrated_model, "model", signature=signature)

        run_id = mlflow.active_run().info.run_id
        save_and_log_plots(y_val, y_prob, run_id)

        # ── Register model & propagate signature ──
        mv = mlflow.register_model(model_info.model_uri, config.MODEL_NAME)

        # Explicitly copy the signature into the registry version
        client = MlflowClient()
        client.set_model_version_tag(
            name=config.MODEL_NAME,
            version=mv.version,
            key="mlflow.modelSignature",
            value=signature.to_dict().__str__(),
        )

        print(f"Run {run_id} complete. Model registered as '{config.MODEL_NAME}' v{mv.version}.")
        print(f"  Signature: {signature}")


if __name__ == "__main__":
    main()

