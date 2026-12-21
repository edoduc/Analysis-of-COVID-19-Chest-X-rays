"""
Register an externally trained deep learning checkpoint (Colab, a teammate's
machine, src.train_cnn) in MLflow, scored on the same frozen splits as every
other model: the rows of the DVC-tracked manifest data/splits.csv.

Which model it is comes from where the file is:
    models/<arch>/x.pt            trained on the lung-masked images (data/processed)
    models/<arch>/no_mask/x.pt    trained on the raw images (data/processed_no_mask)
or from --arch / --data-variant. The run goes to the experiment of that data
variant (src.config.EXPERIMENTS), the same one the ML runs of that variant use.

One run contains:
  - params + tags (git commit, split manifest / processed data md5, data_variant, ...)
  - the evaluation dataset (mlflow.log_input), same digest as the other runs
  - test_* and val_* metrics on that variant's images, classification report
    and confusion matrix; training-time numbers from the checkpoint as colab_*
  - serving_test_* metrics: the packaged model on the raw images the API receives
  - the model packaged as a pyfunc (src/serving), registered as a version of
    'covid_xray_classifier' with the alias 'candidate'

A checkpoint already registered (same weights, split, data variant and
packaging contract) is skipped. Predictions are cached on disk, so a failure
after inference never costs another pass over the images.

Usage:
    uv run python -m src.register_model --checkpoint models/resnet50/new.pt
    uv run python -m src.register_model --checkpoint models/custom_cnn/no_mask/best.pt
    uv run python -m src.register_model --checkpoint elsewhere/w.pt --arch resnet50 --data-variant no_mask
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

from src.config import (
    DATA_VARIANTS,
    DEFAULT_CLASSES,
    EXPERIMENTS,
    MASKED,
    NO_MASK,
    PROCESSED_DIRS,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics, evaluate_deep_model, log_test_dataset, plot_confusion_matrix
from src.logger import get_logger
from src.models.checkpoint import read_checkpoint
from src.serving.pyfunc_models import CONTRACT_VERSION, XrayDeepModel
from src.serving.registry import REGISTERED_MODEL, file_sha256, find_version, log_and_register

load_dotenv()
logger = get_logger(__name__)

DEFAULT_IMG_SIZE = 224
DEFAULT_BATCH_SIZE = 32
CACHE_DIR = REPORTS_DIR / "cache"

# Architectures build_model() knows, with the preprocessing tag logged for them.
ARCH_PREPROCESSING: dict[str, str] = {
    "custom_cnn": "grayscale3",
    "resnet50": "grayscale3+imagenet_norm",
    "mobilenet": "grayscale3+imagenet_norm",
}

# Keys that may exist in a training checkpoint dict (logged as colab_*, NOT as test_*)
COLAB_METRIC_KEYS = ("val_acc", "val_loss", "val_f1_macro", "train_acc", "train_loss", "epoch")


# --------------------------------------------------------------------------- #
# What the checkpoint is
# --------------------------------------------------------------------------- #
def model_cfg_for_checkpoint(
    checkpoint: Path, arch: str | None = None, data_variant: str | None = None
) -> dict[str, Any]:
    """
    Registration config of a checkpoint. The architecture comes from `arch`, else
    from its folder (models/<arch>/x.pt). A file in a `no_mask` subfolder
    (models/<arch>/no_mask/x.pt) was trained on the no-mask images, unless
    `data_variant` says otherwise; any other file on the masked ones.
    """
    checkpoint = Path(checkpoint).resolve()
    folder = checkpoint.parent
    if folder.name.lower() == NO_MASK:
        data_variant = data_variant or NO_MASK
        folder = folder.parent
    data_variant = data_variant or MASKED
    if data_variant not in DATA_VARIANTS:
        raise ValueError(f"Unknown data variant '{data_variant}': one of {list(DATA_VARIANTS)}.")
    arch = (arch or folder.name).lower()
    if arch not in ARCH_PREPROCESSING:
        raise ValueError(
            f"Unknown architecture '{arch}' for {checkpoint.name}: put it in models/<arch>/ "
            f"or pass --arch, with <arch> one of {sorted(ARCH_PREPROCESSING)}."
        )
    images = "lung-masked" if data_variant == MASKED else "raw (no mask)"
    return {
        "name": f"{arch}_{data_variant}_{checkpoint.stem}",
        "arch": arch,
        "data_variant": data_variant,
        "checkpoint": checkpoint,
        "preprocessing": ARCH_PREPROCESSING[arch],
        "description": (
            f"{arch} trained on the {images} COVID-19 chest X-ray images (4 classes). "
            f"Imported from {checkpoint.name}."
        ),
    }


def check_checkpoint(checkpoint: Any, model_cfg: dict[str, Any], split_md5: str) -> None:
    """
    Refuse a checkpoint whose recorded lineage contradicts what it is registered as.
    A bare state dict, or a checkpoint without some keys, is accepted on trust.
    """
    name = model_cfg["checkpoint"].name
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
        raise ValueError(f"{name} class order {list(classes)} != {DEFAULT_CLASSES}")
    variant = checkpoint.get("data_variant")
    if variant is not None and variant != model_cfg["data_variant"]:
        raise ValueError(
            f"{name} records data_variant '{variant}' but is registered as "
            f"'{model_cfg['data_variant']}': move it to the right folder or pass --data-variant."
        )


def image_size(checkpoint: Any) -> int:
    """Input size the checkpoint was trained at (img_size key), else 224."""
    size = checkpoint.get("img_size") if isinstance(checkpoint, dict) else None
    if size is None:
        return DEFAULT_IMG_SIZE
    if isinstance(size, (list, tuple)):
        if len(set(size)) != 1:
            raise ValueError(f"Only square inputs are supported, got img_size {size}.")
        size = size[0]
    size = int(size)
    if size < 1:
        raise ValueError(f"img_size must be positive, got {size}.")
    return size


def colab_metrics(checkpoint: Any) -> dict[str, float]:
    """Numeric training-time metrics stored in a checkpoint dict."""
    metrics: dict[str, float] = {}
    if isinstance(checkpoint, dict):
        for k in COLAB_METRIC_KEYS:
            try:
                metrics[f"colab_{k}"] = float(checkpoint[k])
            except (KeyError, TypeError, ValueError):
                pass
    return metrics


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def get_predictions(
    model_cfg: dict[str, Any],
    ckpt_sha: str,
    split_md5: str,
    loader: DatasetLoader,
    split: str = "test",
    img_size: int = DEFAULT_IMG_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device_name: str | None = None,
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
        img_size=(img_size, img_size),
        batch_size=batch_size,
        device_name=device_name,
        loader=loader,
        split=split,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, y_true=y_true, y_pred=y_pred)
    logger.info("Predictions cached to %s", cache.name)
    return y_true, y_pred


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def register(
    model_cfg: dict[str, Any],
    client: mlflow.MlflowClient,
    loader: DatasetLoader,
    fingerprint: dict[str, str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    device_name: str | None = None,
) -> str:
    """Score, package and register one checkpoint. Returns the (new or existing) version."""
    ckpt: Path = model_cfg["checkpoint"]
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    ckpt_sha = file_sha256(ckpt)
    split_md5 = fingerprint["split_manifest_md5"]

    # Idempotency key: same weights, same split, same images, same packaging contract.
    key_tags = {
        "artifact_sha256": ckpt_sha,
        "split_manifest_md5": split_md5,
        "data_variant": model_cfg["data_variant"],
        "contract_version": CONTRACT_VERSION,
    }
    existing = find_version(client, key_tags)
    if existing:
        logger.info("%s: already registered as %s v%s, skipping.", model_cfg["name"], REGISTERED_MODEL, existing.version)
        return str(existing.version)

    checkpoint = read_checkpoint(ckpt)
    check_checkpoint(checkpoint, model_cfg, split_md5)
    size = image_size(checkpoint)
    logger.info("Registering %s (%s images, %dpx)", model_cfg["name"], model_cfg["data_variant"], size)

    # Test is the frozen final number; validation is what promotion compares on.
    scoring = dict(img_size=size, batch_size=batch_size, device_name=device_name)
    y_true, y_pred = get_predictions(model_cfg, ckpt_sha, split_md5, loader, **scoring)
    y_val_true, y_val_pred = get_predictions(model_cfg, ckpt_sha, split_md5, loader, split="validation", **scoring)

    lineage_tags = {"model_family": model_cfg["arch"], **key_tags, **fingerprint}

    with mlflow.start_run(run_name=f"register_{model_cfg['name']}") as run:
        logger.info("Started run %s", run.info.run_id)
        mlflow.set_tags(
            {
                "framework": "pytorch",
                "registered_post_hoc": "true",
                "registration_source": "src.register_model",
                "git_commit": get_git_commit(),
                "preprocessing": model_cfg["preprocessing"],
                **lineage_tags,
            }
        )
        # arch, img_size and classes are logged from the pyfunc model_config
        mlflow.log_params({"num_classes": len(DEFAULT_CLASSES), "checkpoint_file": ckpt.name})
        training_metrics = colab_metrics(checkpoint)
        if training_metrics:
            mlflow.log_metrics(training_metrics)  # training-time numbers, kept separate

        log_test_dataset(loader, fingerprint)

        val_metrics = compute_metrics(y_val_true, y_val_pred, prefix="val")
        test_metrics = compute_metrics(y_true, y_pred, prefix="test")
        mlflow.log_metrics(val_metrics)
        mlflow.log_metrics(test_metrics)
        logger.info("Validation metrics: %s", {k: round(v, 4) for k, v in val_metrics.items()})
        logger.info("Test metrics: %s", {k: round(v, 4) for k, v in test_metrics.items()})
        mlflow.log_dict(
            classification_report(
                y_true, y_pred, target_names=list(DEFAULT_CLASSES), output_dict=True, zero_division=0
            ),
            "evaluation/classification_report.json",
        )
        cm_path = REPORTS_DIR / f"cm_{model_cfg['name']}.png"
        plot_confusion_matrix(y_true, y_pred, list(DEFAULT_CLASSES), cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        version = log_and_register(
            python_model=XrayDeepModel(),
            artifacts={"weights": str(ckpt)},
            model_config={
                "arch": model_cfg["arch"],
                "img_size": [size, size],
                "classes": list(DEFAULT_CLASSES),
                "state_dict_key": None,  # extract_state_dict finds 'model_state_dict' itself
                "batch_size": batch_size,
            },
            expected_test_pred=y_pred,
            lineage_tags=lineage_tags,
            description=model_cfg["description"],
            loader=loader,
            client=client,
        )
        mlflow.set_tags({"registered_model_name": REGISTERED_MODEL, "registered_model_version": str(version)})
    return str(version)


def use_experiment(client: mlflow.MlflowClient, data_variant: str) -> str:
    name = EXPERIMENTS[data_variant]
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location="mlflow-artifacts:/")
    mlflow.set_experiment(name)
    return name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register an externally trained deep learning checkpoint in MLflow.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="The .pt/.pth file to register.")
    parser.add_argument(
        "--arch",
        choices=sorted(ARCH_PREPROCESSING),
        default=None,
        help="Architecture (default: the checkpoint's folder name, models/<arch>/...).",
    )
    parser.add_argument(
        "--data-variant",
        choices=DATA_VARIANTS,
        default=None,
        help="Images it was trained on (default: no_mask in a 'no_mask' folder, else masked).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> str:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    model_cfg = model_cfg_for_checkpoint(args.checkpoint, args.arch, args.data_variant)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is not set. Check your .env file.")
    mlflow.set_tracking_uri(tracking_uri)
    logger.info("Connected to MLflow Tracking URI: %s", tracking_uri)

    # The model is scored on the images of the variant it was trained on.
    loader = DatasetLoader(processed_dir=PROCESSED_DIRS[model_cfg["data_variant"]])
    fingerprint = loader.fingerprint()  # raises if splits.csv != its committed .dvc
    logger.info("Test split: %d images | %s", len(loader.split_frame("test")), fingerprint)

    client = mlflow.MlflowClient()
    experiment = use_experiment(client, model_cfg["data_variant"])
    logger.info("Experiment: %s", experiment)

    version = register(
        model_cfg,
        client,
        loader,
        fingerprint,
        batch_size=args.batch_size,
        device_name=None if args.device == "auto" else args.device,
    )
    logger.info("Done: %s v%s", REGISTERED_MODEL, version)
    return version


if __name__ == "__main__":
    main()
