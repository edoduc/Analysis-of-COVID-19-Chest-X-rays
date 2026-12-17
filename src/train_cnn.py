"""Fine-tune a pretrained ResNet50 on the manifest-defined chest X-ray splits."""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mlflow.data import from_pandas
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.config import DEFAULT_CLASSES, EXPERIMENTS, NO_MASK, PROCESSED_DIRS, PROJECT_ROOT
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics, evaluate_deep_model, log_test_dataset
from src.logger import get_logger
from src.models.transforms import eval_transform_for

DEFAULT_EXPERIMENT_NAME = EXPERIMENTS[NO_MASK]
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_PROCESSED_DIR = PROCESSED_DIRS[NO_MASK]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "resnet50"
CHECKPOINT_NAME = "resnet50_no_mask_best.pth"
HISTORY_NAME = "resnet50_no_mask_history.csv"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 5e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_SEED = 42
DEFAULT_NUM_WORKERS = 2
DEFAULT_EARLY_STOPPING_PATIENCE = 5
PRETRAINED_WEIGHTS = "ResNet50_Weights.DEFAULT"

logger = get_logger(__name__)


def build_train_transform(image_size: int = DEFAULT_IMAGE_SIZE):
    """Return the training augmentation pipeline used by the ResNet notebook."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=5,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.08)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def select_device(requested: str) -> torch.device:
    """Resolve automatic CUDA selection or validate an explicitly requested device."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(requested)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy in each DataLoader worker from PyTorch's worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_pretrained_model(num_classes: int) -> nn.Module:
    """Create the notebook's ImageNet-pretrained ResNet50 with a new classifier."""
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_dataloaders(
    loader: DatasetLoader,
    *,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = loader.torch_dataset("train", transform=build_train_transform(image_size))
    validation_dataset = loader.torch_dataset(
        "validation", transform=eval_transform_for("resnet50", (image_size, image_size))
    )
    if not train_dataset or not validation_dataset:
        raise ValueError("The train and validation splits must both contain images.")

    generator = torch.Generator().manual_seed(seed)
    common_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_options,
    )
    return train_loader, validation_loader


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in data_loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_training:
                if scaler is None:
                    raise ValueError("A GradScaler is required during training.")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.detach().item()) * len(labels)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(outputs.detach().argmax(dim=1).cpu().tolist())

    if not y_true:
        raise ValueError("Cannot run an epoch with an empty data loader.")

    return {
        "loss": total_loss / len(data_loader.dataset),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=list(range(len(DEFAULT_CLASSES))),
                average="macro",
                zero_division=0,
            )
        ),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    epoch: int,
    train_metrics: dict[str, float],
    validation_metrics: dict[str, float],
    seed: int,
    image_size: int,
    fingerprint: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "epoch": int(epoch),
        "val_f1_macro": float(validation_metrics["f1_macro"]),
        "val_acc": float(validation_metrics["accuracy"]),
        "val_loss": float(validation_metrics["loss"]),
        "train_acc": float(train_metrics["accuracy"]),
        "train_loss": float(train_metrics["loss"]),
        "split_manifest_md5": fingerprint["split_manifest_md5"],
        "processed_data_md5": fingerprint["processed_data_md5"],
        "classes": list(DEFAULT_CLASSES),
        "img_size": int(image_size),
        "seed": int(seed),
        "pretrained_weights": PRETRAINED_WEIGHTS,
        "data_variant": "no_mask",
    }
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> Path:
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("batch-size, epochs, and patience must be positive.")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.num_workers < 0:
        raise ValueError("learning-rate must be positive; weight-decay and num-workers non-negative.")

    processed_dir = Path(args.processed_dir)
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / CHECKPOINT_NAME
    history_path = output_dir / HISTORY_NAME

    loader = DatasetLoader(processed_dir=processed_dir)
    fingerprint = loader.fingerprint()
    device = select_device(args.device)
    set_seed(args.seed)
    train_loader, validation_loader = build_dataloaders(
        loader,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=device,
    )

    tracking_uri = args.tracking_uri or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info(
        "Training ResNet50 on %d train and %d validation images using %s (%s).",
        len(train_loader.dataset),
        len(validation_loader.dataset),
        device,
        device_name,
    )
    logger.info("Checkpoint path: %s", checkpoint_path)

    with mlflow.start_run(run_name="resnet50_no_mask"):
        mlflow.set_tags(
            {
                **fingerprint,
                "model_family": "resnet50",
                "framework": "pytorch",
                "data_variant": "no_mask",
                "training_source": "src.train_cnn",
            }
        )
        mlflow.log_params(
            {
                "model_type": "resnet50",
                "architecture": "resnet50",
                "pretrained_weights": PRETRAINED_WEIGHTS,
                "processed_dataset": processed_dir.name,
                "num_classes": len(DEFAULT_CLASSES),
                "image_size": args.image_size,
                "batch_size": args.batch_size,
                "max_epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "optimizer": "AdamW",
                "loss": "CrossEntropyLoss",
                "scheduler": "ReduceLROnPlateau",
                "scheduler_mode": "max",
                "scheduler_factor": 0.5,
                "scheduler_patience": 2,
                "scheduler_threshold": 1e-3,
                "scheduler_min_lr": 1e-7,
                "early_stopping_patience": args.patience,
                "seed": args.seed,
                "num_workers": args.num_workers,
                "device": str(device),
                "device_name": device_name,
                "mixed_precision": device.type == "cuda",
                "checkpoint_name": CHECKPOINT_NAME,
            }
        )

        validation_rows = loader.split_frame("validation")[
            ["class_name", "image_path"]
        ]
        validation_dataset = from_pandas(
            validation_rows,
            name="covid_xray_validation",
            targets="class_name",
        )
        mlflow.log_input(validation_dataset, context="validation")

        model = build_pretrained_model(len(DEFAULT_CLASSES)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            threshold=1e-3,
            min_lr=1e-7,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_val_f1 = float("-inf")
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, float | int]] = []
        started_at = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                scaler=scaler,
            )
            validation_metrics = run_epoch(
                model,
                validation_loader,
                criterion,
                device,
            )
            scheduler.step(validation_metrics["f1_macro"])
            learning_rate = float(optimizer.param_groups[0]["lr"])

            epoch_metrics = {
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_f1_macro": train_metrics["f1_macro"],
                "val_loss": validation_metrics["loss"],
                "val_accuracy": validation_metrics["accuracy"],
                "val_f1_macro": validation_metrics["f1_macro"],
                "learning_rate": learning_rate,
            }
            mlflow.log_metrics(epoch_metrics, step=epoch)
            history.append({"epoch": epoch, **epoch_metrics})
            logger.info(
                "Epoch %d/%d | train loss %.4f F1 %.4f | val loss %.4f F1 %.4f | lr %.2e",
                epoch,
                args.epochs,
                train_metrics["loss"],
                train_metrics["f1_macro"],
                validation_metrics["loss"],
                validation_metrics["f1_macro"],
                learning_rate,
            )

            if validation_metrics["f1_macro"] > best_val_f1:
                best_val_f1 = validation_metrics["f1_macro"]
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    checkpoint_path,
                    model,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    validation_metrics=validation_metrics,
                    seed=args.seed,
                    image_size=args.image_size,
                    fingerprint=fingerprint,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    logger.info("Early stopping after %d epochs without improvement.", args.patience)
                    break

        elapsed = time.perf_counter() - started_at
        log_test_dataset(loader, fingerprint)
        y_test, y_pred, _ = evaluate_deep_model(
            checkpoint_path,
            arch="resnet50",
            img_size=(args.image_size, args.image_size),
            batch_size=args.batch_size,
            device_name=str(device),
            loader=loader,
        )
        test_metrics = compute_metrics(y_test, y_pred, prefix="test")
        mlflow.log_metrics(test_metrics)
        logger.info("Final test metrics: %s", test_metrics)

        pd.DataFrame(history).to_csv(history_path, index=False)
        mlflow.log_metric("best_val_f1_macro", best_val_f1, step=best_epoch)
        mlflow.log_metric("best_epoch", float(best_epoch), step=best_epoch)
        mlflow.log_metric("training_time_seconds", elapsed)
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(history_path), artifact_path="training")

    logger.info(
        "Training complete. Best validation F1 macro %.4f at epoch %d; checkpoint saved to %s.",
        best_val_f1,
        best_epoch,
        checkpoint_path,
    )
    return checkpoint_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a ResNet50 on the manifest-defined non-masked dataset and track it with MLflow."
    )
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
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=DEFAULT_EARLY_STOPPING_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()