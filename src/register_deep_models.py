"""
Post-hoc registration of externally trained Deep Learning models (Google Colab)
into MLflow, evaluated on the SAME frozen test split as the classical ML models:
the test rows of the DVC-tracked manifest data/splits.csv, read via DatasetLoader.

For each model, ONE run contains:
  - params + tags (git commit, split manifest / processed data DVC md5, preprocessing, ...)
  - the evaluation dataset (mlflow.log_input) -> same "covid_xray_test" digest as ML runs
  - test_* metrics (sklearn), classification report and confusion matrix
  - serving_test_* metrics: the packaged model on the raw images, without lung mask
  - the model packaged as a pyfunc (src/serving), registered as a version of
    'covid_xray_classifier' with the alias 'candidate'

Predictions are cached on disk, so a failure after inference never costs
another full pass over the test set.

Usage:
    uv run src/register_deep_models.py                     # every model in DEEP_MODELS
    uv run python -m src.register_deep_models --checkpoint models/resnet50/new.pt
        # one checkpoint; the architecture is its folder name (models/<arch>/...)
        # unless --arch is given. Exits non-zero if registration fails.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import mlflow
import numpy as np
from sklearn.metrics import classification_report

from src.config import DEFAULT_CLASSES, PROJECT_ROOT, REPORTS_DIR
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics, evaluate_deep_model, log_test_dataset, plot_confusion_matrix
from src.logger import get_logger
from src.models.checkpoint import read_checkpoint
from src.serving.pyfunc_models import CONTRACT_VERSION, XrayDeepModel
from src.serving.registry import REGISTERED_MODEL, file_sha256, find_version, log_and_register

load_dotenv()
logger = get_logger(__name__)

IMG_SIZE = 224
EXPERIMENT_NAME = "Deep_Model_Registry"
CACHE_DIR = REPORTS_DIR / "cache"

# None = use the GPU if available, otherwise CPU. Set to "cpu" to force CPU.
INFERENCE_DEVICE: str | None = None

# Only models trained on the train/validation splits of data/splits.csv belong here.
# Checkpoints that record a `split_manifest_md5` are checked against splits.csv.
DEEP_MODELS: list[dict[str, Any]] = [
    {
        "name": "custom_cnn_xray",
        "arch": "custom_cnn",
        "checkpoint": PROJECT_ROOT / "models" / "custom_cnn" / "best_checkpoint.pt",
        "state_dict_key": "model_state_dict",
        "preprocessing": "grayscale3",
        "description": "Custom CNN trained from scratch for COVID-19 Chest X-Ray classification (4 classes).",
    },
    {
        "name": "resnet50_xray",
        "arch": "resnet50",
        "checkpoint": PROJECT_ROOT / "models" / "resnet50" / "resnet50_best.pth",
        "state_dict_key": None,
        "preprocessing": "grayscale3+imagenet_norm",
        "description": "ResNet50 fine-tuned for COVID-19 Chest X-Ray classification (4 classes).",
    },
]

# Architectures build_model() knows, with the preprocessing tag logged for them.
ARCH_PREPROCESSING: dict[str, str] = {
    "custom_cnn": "grayscale3",
    "resnet50": "grayscale3+imagenet_norm",
    "mobilenet": "grayscale3+imagenet_norm",
}


def model_cfg_for_checkpoint(checkpoint: Path, arch: str | None = None) -> dict[str, Any]:
    """
    Registration config for a checkpoint outside DEEP_MODELS. The architecture
    comes from `arch`, else from the folder the file is in (models/<arch>/x.pt).
    """
    checkpoint = Path(checkpoint).resolve()
    arch = (arch or checkpoint.parent.name).lower()
    if arch not in ARCH_PREPROCESSING:
        raise ValueError(
            f"Unknown architecture '{arch}' for {checkpoint.name}: put it in models/<arch>/ "
            f"or pass --arch, with <arch> one of {sorted(ARCH_PREPROCESSING)}."
        )
    return {
        "name": f"{arch}_{checkpoint.stem}",
        "arch": arch,
        "checkpoint": checkpoint,
        "state_dict_key": None,  # extract_state_dict finds 'model_state_dict' itself
        "preprocessing": ARCH_PREPROCESSING[arch],
        "description": f"{arch} checkpoint for COVID-19 Chest X-Ray classification (4 classes).",
    }


# Keys that may exist in a Colab checkpoint dict (logged as colab_*, NOT as test_*)
COLAB_METRIC_KEYS = ("val_acc", "val_loss", "val_f1_macro", "train_acc", "train_loss", "epoch")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def check_checkpoint_lineage(checkpoint: Any, name: str, split_md5: str) -> None:
    """
    Refuse a checkpoint whose recorded training split is not the current splits.csv.
    Older checkpoints without the key (ResNet) are accepted.
    """
    if not isinstance(checkpoint, dict):
        return
    trained_on = checkpoint.get("split_manifest_md5")
    if trained_on is not None and trained_on != split_md5:
        raise ValueError(
            f"{name} was trained on splits.csv md5 {trained_on}, "
            f"but the current split is {split_md5}: its test metrics would be leaked."
        )
    classes = checkpoint.get("classes")
    if classes is not None and list(classes) != list(DEFAULT_CLASSES):
        raise ValueError(f"{name} class order {classes} != {DEFAULT_CLASSES}")


def colab_metrics(checkpoint: Any) -> dict[str, float]:
    """Numeric training-time metrics stored in a Colab checkpoint dict."""
    metrics: dict[str, float] = {}
    if isinstance(checkpoint, dict):
        for k in COLAB_METRIC_KEYS:
            try:
                metrics[f"colab_{k}"] = float(checkpoint[k])
            except (KeyError, TypeError, ValueError):
                pass
    return metrics


def get_predictions(
    model_cfg: dict[str, Any],
    ckpt_sha: str,
    split_md5: str,
    loader: DatasetLoader,
    split: str = "test",
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a split (frozen test split by default), or reload cached predictions."""
    suffix = "" if split == "test" else f"_{split}"
    cache = CACHE_DIR / f"preds_{model_cfg['name']}_{ckpt_sha[:12]}_{split_md5[:12]}{suffix}.npz"
    if cache.exists():
        d = np.load(cache)
        logger.info("Loaded cached predictions from %s", cache.name)
        return d["y_true"], d["y_pred"]

    y_true, y_pred, _ = evaluate_deep_model(
        model_cfg["checkpoint"],
        arch=model_cfg["arch"],
        img_size=(IMG_SIZE, IMG_SIZE),
        device_name=INFERENCE_DEVICE,
        loader=loader,
        split=split,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, y_true=y_true, y_pred=y_pred)
    logger.info("Predictions cached to %s", cache.name)
    return y_true, y_pred


# --------------------------------------------------------------------------- #
# Main logic
# --------------------------------------------------------------------------- #
def register_model_to_mlflow(
    model_cfg: dict[str, Any],
    client: mlflow.MlflowClient,
    git_commit: str,
    loader: DatasetLoader,
    fingerprint: dict[str, str],
) -> None:
    model_name = model_cfg["name"]
    ckpt: Path = model_cfg["checkpoint"]
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt}")
    ckpt_sha = file_sha256(ckpt)
    split_md5 = fingerprint["split_manifest_md5"]

    # Idempotency key: same weights, same split, same packaging contract.
    key_tags = {
        "artifact_sha256": ckpt_sha,
        "split_manifest_md5": split_md5,
        "contract_version": CONTRACT_VERSION,
    }
    existing = find_version(client, key_tags)
    if existing:
        logger.info("%s: already registered as %s v%s, skipping.", model_name, REGISTERED_MODEL, existing.version)
        return

    checkpoint = read_checkpoint(ckpt)
    check_checkpoint_lineage(checkpoint, ckpt.name, split_md5)
    logger.info("Registering model: %s", model_name)

    # 1. Predictions on the frozen test split, and on the validation split that
    #    promotion compares versions on (both cached)
    y_true, y_pred = get_predictions(model_cfg, ckpt_sha, split_md5, loader)
    y_val_true, y_val_pred = get_predictions(model_cfg, ckpt_sha, split_md5, loader, split="validation")

    lineage_tags = {
        "model_family": model_cfg["arch"],
        "artifact_sha256": ckpt_sha,
        **fingerprint,
    }

    with mlflow.start_run(run_name=f"register_{model_name}") as run:
        logger.info("Started run %s", run.info.run_id)
        mlflow.set_tags(
            {
                "source": "google_colab",
                "framework": "pytorch",
                "registered_post_hoc": "true",
                "metrics_source": "recomputed_on_frozen_test_set",
                "git_commit": git_commit,
                "preprocessing": model_cfg["preprocessing"],
                **lineage_tags,
            }
        )
        mlflow.log_params(
            {
                # arch, img_size and classes are logged from the pyfunc model_config
                "num_classes": len(DEFAULT_CLASSES),
                "checkpoint_file": ckpt.name,
            }
        )
        training_metrics = colab_metrics(checkpoint)
        if training_metrics:
            mlflow.log_metrics(training_metrics)  # training-time numbers, kept separate

        logger.info("Logging evaluation dataset...")
        log_test_dataset(loader, fingerprint)

        val_metrics = compute_metrics(y_val_true, y_val_pred, prefix="val")
        mlflow.log_metrics(val_metrics)
        logger.info("Validation metrics: %s", {k: round(v, 4) for k, v in val_metrics.items()})

        logger.info("Logging test metrics...")
        metrics = compute_metrics(y_true, y_pred)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(
            classification_report(
                y_true, y_pred, target_names=list(DEFAULT_CLASSES), output_dict=True, zero_division=0
            ),
            "evaluation/classification_report.json",
        )
        logger.info("Test metrics: %s", {k: round(v, 4) for k, v in metrics.items()})

        logger.info("Logging confusion matrix...")
        cm_path = REPORTS_DIR / f"cm_{model_name}.png"
        plot_confusion_matrix(y_true, y_pred, list(DEFAULT_CLASSES), cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        log_and_register(
            python_model=XrayDeepModel(),
            artifacts={"weights": str(ckpt)},
            model_config={
                "arch": model_cfg["arch"],
                "img_size": [IMG_SIZE, IMG_SIZE],
                "classes": list(DEFAULT_CLASSES),
                "state_dict_key": model_cfg["state_dict_key"],
            },
            expected_test_pred=y_pred,
            lineage_tags=lineage_tags,
            description=f"{model_cfg['description']} Imported from {ckpt.name}.",
            loader=loader,
            client=client,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register deep learning checkpoints in MLflow.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Register only this checkpoint (default: every model in DEEP_MODELS).",
    )
    parser.add_argument(
        "--arch",
        choices=sorted(ARCH_PREPROCESSING),
        default=None,
        help="Architecture of --checkpoint (default: the name of its folder).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    single_cfg = model_cfg_for_checkpoint(args.checkpoint, args.arch) if args.checkpoint else None

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is not set. Check your .env file.")

    mlflow.set_tracking_uri(tracking_uri)
    logger.info("Connected to MLflow Tracking URI: %s", tracking_uri)

    loader = DatasetLoader()
    fingerprint = loader.fingerprint()  # raises if splits.csv != its committed .dvc
    git_commit = get_git_commit()
    logger.info(
        "Test split: %d images | git=%s | %s",
        len(loader.split_frame("test")), git_commit[:8], fingerprint,
    )

    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        client.create_experiment(EXPERIMENT_NAME, artifact_location="mlflow-artifacts:/")
    mlflow.set_experiment(EXPERIMENT_NAME)

    if single_cfg is not None:
        # One explicit checkpoint: let any failure propagate (non-zero exit).
        register_model_to_mlflow(single_cfg, client, git_commit, loader, fingerprint)
        logger.info("Registration script finished.")
        return

    for model_cfg in DEEP_MODELS:
        try:
            register_model_to_mlflow(model_cfg, client, git_commit, loader, fingerprint)
        except Exception:
            logger.exception("Failed to register %s", model_cfg["name"])

    logger.info("Registration script finished.")


if __name__ == "__main__":
    main()
