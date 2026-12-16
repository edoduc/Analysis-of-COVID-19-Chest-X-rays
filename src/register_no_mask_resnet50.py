"""Register a locally trained no-mask ResNet50 as an API-compatible MLflow model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import mlflow
import torch

from src.config import DEFAULT_CLASSES, PROJECT_ROOT
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics, evaluate_deep_model, log_test_dataset
from src.logger import get_logger
from src.models.checkpoint import read_checkpoint
from src.serving.pyfunc_models import CONTRACT_VERSION, XrayDeepModel
from src.serving.registry import REGISTERED_MODEL, file_sha256, find_version, log_and_register

load_dotenv()
logger = get_logger(__name__)

DEFAULT_EXPERIMENT_NAME = "XRay_NoMask_ML"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_no_mask"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "resnet50" / "resnet50_no_mask_best.pth"
DEFAULT_BATCH_SIZE = 32


def validate_checkpoint(checkpoint: Any, fingerprint: dict[str, str]) -> dict[str, Any]:
    """Reject checkpoints that are not from the no-mask training split."""
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state_dict"), dict
    ):
        raise ValueError("Expected a training checkpoint containing 'model_state_dict'.")
    if not checkpoint["model_state_dict"]:
        raise ValueError("Checkpoint 'model_state_dict' is empty.")
    if checkpoint.get("data_variant") != "no_mask":
        raise ValueError("Checkpoint is not marked as trained on the no-mask dataset.")
    if checkpoint.get("split_manifest_md5") != fingerprint["split_manifest_md5"]:
        raise ValueError(
            "Checkpoint split_manifest_md5 does not match the current data/splits.csv."
        )
    if checkpoint.get("classes") != list(DEFAULT_CLASSES):
        raise ValueError(
            f"Checkpoint classes {checkpoint.get('classes')} do not match {DEFAULT_CLASSES}."
        )
    try:
        image_size = int(checkpoint["img_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint must contain a valid 'img_size'.") from exc
    if image_size < 1:
        raise ValueError("Checkpoint 'img_size' must be positive.")
    return checkpoint


def register(args: argparse.Namespace) -> str:
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")

    tracking_uri = args.tracking_uri or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    loader = DatasetLoader(processed_dir=Path(args.processed_dir))
    fingerprint = loader.fingerprint()
    checkpoint = validate_checkpoint(read_checkpoint(checkpoint_path), fingerprint)
    checkpoint_sha = file_sha256(checkpoint_path)
    image_size = int(checkpoint["img_size"])

    lineage_tags = {
        **fingerprint,
        "model_family": "resnet50",
        "data_variant": "no_mask",
        "artifact_sha256": checkpoint_sha,
    }
    idempotency_tags = {
        "artifact_sha256": checkpoint_sha,
        "split_manifest_md5": fingerprint["split_manifest_md5"],
        "data_variant": "no_mask",
        "contract_version": CONTRACT_VERSION,
    }
    client = mlflow.MlflowClient()
    existing = find_version(client, idempotency_tags)
    if existing is not None:
        logger.info(
            "Checkpoint is already registered as %s version %s; skipping.",
            REGISTERED_MODEL,
            existing.version,
        )
        return str(existing.version)

    device_name = None if args.device == "auto" else args.device
    if device_name is not None:
        os.environ["XRAY_DEVICE"] = device_name

    y_true, y_pred, _ = evaluate_deep_model(
        checkpoint_path,
        arch="resnet50",
        img_size=(image_size, image_size),
        batch_size=args.batch_size,
        device_name=device_name,
        loader=loader,
    )
    test_metrics = compute_metrics(y_true, y_pred, prefix="test")
    # Promotion compares versions on validation, so score that split too.
    y_val_true, y_val_pred, _ = evaluate_deep_model(
        checkpoint_path,
        arch="resnet50",
        img_size=(image_size, image_size),
        batch_size=args.batch_size,
        device_name=device_name,
        loader=loader,
        split="validation",
    )
    val_metrics = compute_metrics(y_val_true, y_val_pred, prefix="val")

    with mlflow.start_run(run_name=args.run_name):
        mlflow.set_tags(
            {
                **lineage_tags,
                "framework": "pytorch",
                "registration_source": "src.register_no_mask_resnet50",
            }
        )
        mlflow.log_params(
            {
                "model_type": "resnet50",
                "architecture": "resnet50",
                "data_variant": "no_mask",
                "checkpoint_file": checkpoint_path.name,
                "checkpoint_sha256": checkpoint_sha,
                "image_size": image_size,
                "batch_size": args.batch_size,
                "registration_device": args.device,
                "registered_model_name": REGISTERED_MODEL,
            }
        )
        log_test_dataset(loader, fingerprint)
        mlflow.log_metrics(test_metrics)
        mlflow.log_metrics(val_metrics)
        logger.info("Frozen test metrics: %s", test_metrics)
        logger.info("Validation metrics: %s", val_metrics)

        version = log_and_register(
            python_model=XrayDeepModel(),
            artifacts={"weights": str(checkpoint_path.resolve())},
            model_config={
                "arch": "resnet50",
                "img_size": [image_size, image_size],
                "classes": list(DEFAULT_CLASSES),
                "state_dict_key": "model_state_dict",
                "batch_size": args.batch_size,
            },
            expected_test_pred=y_pred,
            lineage_tags=lineage_tags,
            description=(
                "ResNet50 trained on the no-mask COVID-19 chest X-ray dataset; "
                "accepts raw image bytes and applies the project's no-mask preprocessing."
            ),
            loader=loader,
            client=client,
        )
        mlflow.set_tags(
            {
                "registered_model_name": REGISTERED_MODEL,
                "registered_model_version": str(version),
                "registered_model_alias": "candidate",
            }
        )

    logger.info(
        "Registered %s version %s with alias 'candidate'.",
        REGISTERED_MODEL,
        version,
    )
    return version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Register the no-mask ResNet50 checkpoint for API serving."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument(
        "--experiment-name",
        "--exp_name",
        dest="experiment_name",
        default=DEFAULT_EXPERIMENT_NAME,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-name", default="register_resnet50_no_mask")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    register(args)


if __name__ == "__main__":
    main()