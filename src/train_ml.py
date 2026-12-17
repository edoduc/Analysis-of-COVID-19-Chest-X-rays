"""
Training pipeline for classical machine learning models with MLflow tracking and feature scaling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import os
from typing import Any, Sequence

import joblib
import mlflow
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import DEFAULT_CLASSES, EXPERIMENTS, FEATURES_DIR, MODELS_DIR, PROCESSED_DIRS, data_variant_of, load_config
from src.data_loader import DatasetLoader, read_dvc_md5
from src.evaluate import compute_metrics, log_test_dataset
from src.feature_extraction_ml import assert_features_match
from src.logger import get_logger
from src.serving.pyfunc_models import CONTRACT_VERSION, XrayFeatureModel
from src.serving.registry import REGISTERED_MODEL, file_sha256, find_version, log_and_register

DEFAULT_MIN_VAL_F1 = 0.75
DEFAULT_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

logger = get_logger(__name__)


def load_and_combine_features(
    features_dir: Path, split_name: str, feature_list: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Dynamically loads and horizontally stacks requested feature arrays (.npy).
    """
    feature_arrays = []

    for feat in feature_list:
        file_path = features_dir / f"X_{split_name}_{feat}.npy"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Could not find {file_path}. Did you run feature extraction for '{feat}'?"
            )

        logger.info("Loading '%s' features for %s...", feat, split_name)
        data = np.load(file_path)
        feature_arrays.append(data)

    x_combined = np.hstack(feature_arrays)
    y_path = features_dir / f"y_{split_name}.npy"
    if not y_path.exists():
        raise FileNotFoundError(f"Missing label file: {y_path}")
    y = np.load(y_path)

    return x_combined, y


def build_estimator(model_name: str, models_config: dict[str, Any]) -> Any:
    """
    Instantiates the machine learning classifier based on config.
    """
    model_name = model_name.lower()
    if model_name == "svm":
        cfg = models_config.get("svm", {})
        return SVC(
            kernel=cfg.get("kernel", "rbf"),
            class_weight=cfg.get("class_weight", "balanced"),
            probability=True,
            random_state=cfg.get("random_state", 42),
        )
    elif model_name == "rf":
        cfg = models_config.get("rf", {})
        return RandomForestClassifier(
            n_estimators=cfg.get("n_estimators", 100),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=cfg.get("random_state", 42),
            n_jobs=-1,
        )
    elif model_name == "xgb":
        cfg = models_config.get("xgb", {})
        return XGBClassifier(
            n_estimators=cfg.get("n_estimators", 150),
            learning_rate=cfg.get("learning_rate", 0.1),
            max_depth=cfg.get("max_depth", 4),
            random_state=cfg.get("random_state", 42),
            n_jobs=-1,
        )
    else:
        raise ValueError(
            f"Model '{model_name}' not supported. Choose from 'svm', 'rf', 'xgb'."
        )


def build_pipeline(
    model_name: str, models_config: dict[str, Any], use_scaler: bool = True
) -> Pipeline:
    """
    Wraps estimator in a Scikit-Learn Pipeline with optional StandardScaler.
    Production best practice: pipeline encapsulates feature scaling parameters.
    """
    estimator = build_estimator(model_name, models_config)
    steps = []
    # SVMs strictly benefit from scaling. Trees are scale-invariant, but scaling doesn't hurt them.
    if use_scaler or model_name == "svm":
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def predict_labels(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """
    Class = argmax of predict_proba, exactly what the served pyfunc returns.
    Not pipeline.predict(): for SVC(probability=True), predict() uses the decision
    function and can disagree with the calibrated probabilities on borderline images.
    """
    return pipeline.classes_[np.argmax(pipeline.predict_proba(x), axis=1)]


def train(
    model_name: str = "rf",
    features: Sequence[str] = ("stats", "hog"),
    exp_name: str | None = None,
    use_scaler: bool = True,
    config_path: Path | str | None = None,
    min_val_f1: float | None = None,
    features_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
    tracking_uri: str | None = None,
) -> None:
    """
    Full training workflow: fit on train, score on validation and test, log the run,
    and register the packaged model if val_f1_macro >= min_val_f1.
    The run goes to the experiment of the features' data variant unless exp_name is given.
    """
    config = load_config(config_path)
    models_config = config.get("models", {})
    fe_config = config.get("feature_extraction", {})
    if min_val_f1 is None:
        min_val_f1 = config.get("registration", {}).get("min_val_f1_macro", DEFAULT_MIN_VAL_F1)

    models_dir = MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    selected_features_dir = Path(features_dir) if features_dir is not None else Path(FEATURES_DIR)
    data_variant = data_variant_of(selected_features_dir)
    # Features of one variant are checked against the images of the same variant.
    selected_processed_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIRS[data_variant]
    exp_name = exp_name or EXPERIMENTS[data_variant]

    # Refuse features with labels that do not match the DVC-committed split manifest.
    loader = DatasetLoader(processed_dir=selected_processed_dir)
    fingerprint = loader.fingerprint()
    assert_features_match(selected_features_dir, loader, ("train", "validation", "test"))

    logger.info("Preparing to train %s with features: %s", model_name.upper(), features)
    x_train, y_train = load_and_combine_features(selected_features_dir, "train", features)
    x_val, y_val = load_and_combine_features(selected_features_dir, "validation", features)
    x_test, y_test = load_and_combine_features(selected_features_dir, "test", features)

    logger.info("Training matrix shape: %s", x_train.shape)
    logger.info("Testing matrix shape: %s", x_test.shape)

    tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)

    logger.info("MLflow Tracking URI: %s", mlflow.get_tracking_uri())

    mlflow.set_experiment(exp_name)
    run_name = f"{model_name}_{'_'.join(features)}"
    features_data_md5 = read_dvc_md5(selected_features_dir) or "unknown"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("features_used", list(features))
        mlflow.log_param("feature_vector_size", x_train.shape[1])
        mlflow.log_param("use_scaler", use_scaler)
        mlflow.log_param("features_dataset", selected_features_dir.name)
        mlflow.log_param("processed_dataset", selected_processed_dir.name)
        mlflow.set_tag("features_data_md5", features_data_md5)
        mlflow.set_tag("data_variant", data_variant)
        log_test_dataset(loader, fingerprint)

        spec_config = models_config.get(model_name, {})
        for param_name, param_val in spec_config.items():
            mlflow.log_param(f"hyperparam_{param_name}", param_val)

        logger.info("Building model pipeline (scaler=%s)...", use_scaler)
        pipeline = build_pipeline(model_name, models_config, use_scaler=use_scaler)

        logger.info("Training pipeline...")
        pipeline.fit(x_train, y_train)
        logger.info("Training completed.")

        # Validation drives model selection; test stays a final, untouched number.
        val_metrics = compute_metrics(y_val, predict_labels(pipeline, x_val), prefix="val")
        y_pred = predict_labels(pipeline, x_test)
        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics({**val_metrics, **metrics})
        logger.info("Validation metrics: %s", {k: round(v, 4) for k, v in val_metrics.items()})
        logger.info("Test metrics: %s", {k: round(v, 4) for k, v in metrics.items()})

        dataset_suffix = (
            ""
            if selected_features_dir.resolve() == Path(FEATURES_DIR).resolve()
            else f"_{selected_features_dir.name}"
        )
        model_path = models_dir / f"{model_name}_{'_'.join(features)}{dataset_suffix}.joblib"
        joblib.dump(pipeline, model_path)
        logger.info("Model pipeline saved locally to %s", model_path)

        if val_metrics["val_f1_macro"] < min_val_f1:
            mlflow.set_tag("registered", f"false (val_f1_macro < {min_val_f1})")
            logger.info("val_f1_macro %.4f < %.2f: not registered.", val_metrics["val_f1_macro"], min_val_f1)
            return

        register_pipeline(
            pipeline_path=model_path,
            model_name=model_name,
            features=features,
            spec_config=spec_config,
            use_scaler=use_scaler,
            fe_config=fe_config,
            features_dir=selected_features_dir,
            y_pred=y_pred,
            loader=loader,
            fingerprint=fingerprint,
        )


def register_pipeline(
    *,
    pipeline_path: Path,
    model_name: str,
    features: Sequence[str],
    spec_config: dict[str, Any],
    use_scaler: bool,
    fe_config: dict[str, Any],
    features_dir: Path,
    y_pred: np.ndarray,
    loader: DatasetLoader,
    fingerprint: dict[str, str],
) -> None:
    """Packages the pipeline with its feature extraction and registers it (inside the active run)."""
    client = mlflow.MlflowClient()
    model_config = {
        "features": list(features),
        "lbp": fe_config.get("lbp", {}),
        "hog": fe_config.get("hog", {}),
        "classes": list(DEFAULT_CLASSES),
    }
    # Same model, same features, same data -> same registered version (the
    # .joblib bytes may differ between two identical trainings).
    recipe = {"model": model_name, "hyperparams": spec_config, "use_scaler": use_scaler, **model_config}
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    key_tags = {
        "recipe_sha256": recipe_sha,
        "split_manifest_md5": fingerprint["split_manifest_md5"],
        "features_data_md5": read_dvc_md5(features_dir) or "unknown",
        "contract_version": CONTRACT_VERSION,
    }
    existing = find_version(client, key_tags)
    if existing:
        mlflow.set_tag("registered", f"already as v{existing.version}")
        logger.info("Same recipe already registered as %s v%s, skipping.", REGISTERED_MODEL, existing.version)
        return

    version = log_and_register(
        python_model=XrayFeatureModel(),
        artifacts={"pipeline": str(pipeline_path)},
        model_config=model_config,
        expected_test_pred=y_pred,
        lineage_tags={
            **key_tags,
            "model_family": model_name,
            "features": ",".join(features),
            "data_variant": data_variant_of(features_dir),
            "artifact_sha256": file_sha256(pipeline_path),
            **fingerprint,
        },
        description=f"{model_name.upper()} on {'+'.join(features)} features (scaler={use_scaler}).",
        loader=loader,
        client=client,
    )
    mlflow.set_tag("registered", f"v{version}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ML models on extracted X-Ray features."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["svm", "rf", "xgb"],
        default="rf",
        help="Model architecture to train",
    )
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=["stats", "hog"],
        help="List of features to combine (e.g., stats hog lbp)",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="MLflow experiment (default: XRay_Masked, or XRay_NoMask for *_no_mask features)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.json",
    )
    parser.add_argument(
        "--features-dir",
        type=str,
        default=None,
        help="Path to the DVC-tracked feature matrices",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="Path to the processed images used for the manifest",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow server URI (defaults to MLFLOW_TRACKING_URI or local Docker MLflow)",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable StandardScaler in pipeline",
    )
    parser.add_argument(
        "--min-val-f1",
        type=float,
        default=None,
        help="Register only if val_f1_macro >= this (default: config.json registration.min_val_f1_macro, else 0.75)",
    )
    args = parser.parse_args()

    train(
        model_name=args.model,
        features=args.features,
        exp_name=args.exp_name,
        use_scaler=not args.no_scale,
        config_path=args.config,
        min_val_f1=args.min_val_f1,
        features_dir=args.features_dir,
        processed_dir=args.processed_dir,
        tracking_uri=args.tracking_uri,
    )


if __name__ == "__main__":
    main()
