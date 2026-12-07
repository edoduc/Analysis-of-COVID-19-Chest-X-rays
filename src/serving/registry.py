"""
One way to package and register any model (DL or ML) as the pyfunc contract
of src/serving/pyfunc_models.py, under a single registered model name.

Every registration:
  1. logs the pyfunc (code, weights, config, signature) in the active run;
  2. reloads it and checks it reproduces the run's test predictions (parity);
  3. logs `serving_test_*` metrics: the full chain on the RAW test images,
     i.e. what the API will really see (no lung mask);
  4. registers the version WITH its lineage tags in one call, alias 'candidate'.
"""

from __future__ import annotations

import gc
import importlib.metadata
from pathlib import Path
from typing import Iterable

import cv2
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from src.config import DEFAULT_CLASSES, PROJECT_ROOT
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics
from src.logger import get_logger
from src.serving.pyfunc_models import CONTRACT_VERSION, IMAGE_COLUMN, XrayModel

logger = get_logger(__name__)

REGISTERED_MODEL = "covid_xray_classifier"
CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"
CHUNK = 256  # images held in memory at once during the checks

# Distributions the packaged model imports (pinned to the current environment).
REQUIREMENTS = (
    "mlflow", "numpy", "pandas", "opencv-python", "pillow", "scipy", "scikit-image",
    "scikit-learn", "xgboost", "joblib", "tqdm", "python-dotenv", "pyyaml",
    "torch", "torchvision",
)


class ParityError(RuntimeError):
    """The packaged model does not reproduce the run's own test predictions."""


def pip_requirements() -> list[str]:
    reqs = []
    for dist in REQUIREMENTS:
        try:
            reqs.append(f"{dist}=={importlib.metadata.version(dist).split('+')[0]}")
        except importlib.metadata.PackageNotFoundError:
            pass
    return reqs


def signature(classes: Iterable[str] = DEFAULT_CLASSES) -> ModelSignature:
    return ModelSignature(
        inputs=Schema([ColSpec("binary", IMAGE_COLUMN)]),
        outputs=Schema([ColSpec("double", c) for c in classes]),
    )


def find_version(client: mlflow.MlflowClient, key_tags: dict[str, str]):
    """An existing version whose tags contain all `key_tags` (idempotency), else None."""
    try:
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
    except mlflow.exceptions.MlflowException:
        return None
    for v in versions:
        if all(v.tags.get(k) == str(val) for k, val in key_tags.items()):
            return v
    return None


def _chunks(items: list, size: int = CHUNK):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def check_parity(model: XrayModel, loader: DatasetLoader, expected_pred: np.ndarray) -> None:
    """The packaged model must give the run's predictions on the processed test images."""
    paths = [loader.processed_dir / p for p in loader.split_frame("test")["image_path"]]
    pred = np.concatenate([
        model.predict_processed([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in chunk]).argmax(axis=1)
        for chunk in _chunks(paths)
    ])
    mismatches = int((pred != np.asarray(expected_pred)).sum())
    if mismatches:
        raise ParityError(
            f"Packaged model disagrees with the evaluated model on {mismatches}/{len(paths)} test images."
        )
    logger.info("Parity check passed on %d test images.", len(paths))


def serving_metrics(model: mlflow.pyfunc.PyFuncModel, loader: DatasetLoader) -> dict[str, float]:
    """Full chain (bytes -> preprocessing without mask -> model) on the raw test images."""
    paths = loader.raw_paths("test")
    pred = np.concatenate([
        model.predict(pd.DataFrame({IMAGE_COLUMN: [p.read_bytes() for p in chunk]})).to_numpy().argmax(axis=1)
        for chunk in _chunks(paths)
    ])
    return compute_metrics(loader.labels("test"), pred, prefix="serving_test")


def free_memory() -> None:
    """Returns the memory of models that are no longer referenced (RAM and GPU)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def log_and_register(
    *,
    python_model: XrayModel,
    artifacts: dict[str, str],
    model_config: dict,
    expected_test_pred: np.ndarray,
    lineage_tags: dict[str, str],
    description: str,
    loader: DatasetLoader,
    client: mlflow.MlflowClient,
) -> str:
    """Must run inside an active MLflow run. Returns the registered version number."""
    tags = {**{k: str(v) for k, v in lineage_tags.items()}, "contract_version": CONTRACT_VERSION}

    logger.info("Logging the pyfunc model...")
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=python_model,
        artifacts=artifacts,
        model_config=model_config,
        code_paths=[str(PROJECT_ROOT / "src")],
        signature=signature(model_config["classes"]),
        # No input_example on purpose: MLflow would load and run a second copy
        # of the model to validate it. The parity check below is stricter.
        pip_requirements=pip_requirements(),
    )

    loaded = mlflow.pyfunc.load_model(info.model_uri)
    try:
        check_parity(loaded.unwrap_python_model(), loader, expected_test_pred)
        logger.info("Scoring the full serving chain on the raw test images...")
        metrics = serving_metrics(loaded, loader)
    finally:
        del loaded
        free_memory()
    mlflow.log_metrics(metrics)
    logger.info("Serving metrics (no mask): %s", {k: round(v, 4) for k, v in metrics.items()})

    version = mlflow.register_model(info.model_uri, REGISTERED_MODEL, tags=tags).version
    client.update_model_version(REGISTERED_MODEL, version, description=description)
    client.set_registered_model_alias(REGISTERED_MODEL, CANDIDATE_ALIAS, version)
    if not client.get_registered_model(REGISTERED_MODEL).description:
        client.update_registered_model(
            REGISTERED_MODEL,
            description="COVID-19 chest X-ray classifier (4 classes). Input: raw image bytes; "
            "output: one probability per class. Every version embeds its own preprocessing.",
        )
    logger.info("Registered %s version %s (alias '%s')", REGISTERED_MODEL, version, CANDIDATE_ALIAS)
    return version


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
