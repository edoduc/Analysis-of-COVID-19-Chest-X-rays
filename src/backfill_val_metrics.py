"""
Backfill validation metrics (val_*) on deep learning versions of the served model
that were registered before registration scored the validation split.

For each such version: download its registered weights and model_config,
re-score the frozen test split and check it reproduces the logged
test_f1_macro (proof that the right images and preprocessing are used), then
score the validation split and log val_* metrics on the version's run.

Dry run by default: nothing is written without --apply.

Usage:
    uv run python -m src.backfill_val_metrics              # dry run, all deep versions
    uv run python -m src.backfill_val_metrics --apply --versions 30 31
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import mlflow
import yaml

from src.config import PROJECT_ROOT
from src.data_loader import DatasetLoader
from src.evaluate import compute_metrics, evaluate_deep_model
from src.logger import get_logger
from src.serving.registry import REGISTERED_MODEL

load_dotenv()
logger = get_logger(__name__)

DEEP_FAMILIES = {"custom_cnn", "resnet50", "mobilenet"}
PROCESSED_DIRS = {
    None: PROJECT_ROOT / "data" / "processed",
    "no_mask": PROJECT_ROOT / "data" / "processed_no_mask",
}
# Re-scored test F1 must match the logged one this closely, or nothing is written.
TEST_F1_TOLERANCE = 1e-3


def needs_backfill(family: str, metrics: dict[str, float]) -> bool:
    return family in DEEP_FAMILIES and "val_f1_macro" not in metrics


def read_registered_model(model_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Weights file and model_config of a downloaded pyfunc model."""
    mlmodel = yaml.safe_load((model_dir / "MLmodel").read_text(encoding="utf-8"))
    pyfunc = mlmodel["flavors"]["python_function"]
    weights = model_dir / pyfunc["artifacts"]["weights"]["path"]
    return weights, pyfunc["config"]  # MLmodel stores model_config under "config"


def score(weights: Path, config: dict[str, Any], loader: DatasetLoader, split: str) -> dict[str, float]:
    y_true, y_pred, _ = evaluate_deep_model(
        weights,
        arch=config["arch"],
        img_size=tuple(config["img_size"]),
        batch_size=int(config.get("batch_size", 32)),
        loader=loader,
        split=split,
    )
    return compute_metrics(y_true, y_pred, prefix="val" if split == "validation" else split)


def backfill_version(client: mlflow.MlflowClient, version: str, split_md5: str, apply: bool) -> str:
    v = client.get_model_version(REGISTERED_MODEL, version)
    family = v.tags.get("model_family", "?")
    metrics = client.get_run(v.run_id).data.metrics
    if not needs_backfill(family, metrics):
        return "skip: not a deep model, or val_f1_macro already logged"
    if v.tags.get("split_manifest_md5") != split_md5:
        return "skip: registered on another split manifest"
    variant = v.tags.get("data_variant")
    if variant not in PROCESSED_DIRS:
        return f"skip: unknown data_variant {variant!r}"

    loader = DatasetLoader(processed_dir=PROCESSED_DIRS[variant])
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(
            mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{REGISTERED_MODEL}/{version}", dst_path=tmp)
        )
        weights, config = read_registered_model(model_dir)

        test = score(weights, config, loader, "test")
        logged = metrics.get("test_f1_macro")
        if logged is None or abs(test["test_f1_macro"] - logged) > TEST_F1_TOLERANCE:
            return f"REFUSED: re-scored test F1 {test['test_f1_macro']:.4f} != logged {logged}"

        val = score(weights, config, loader, "validation")

    summary = f"val_f1_macro={val['val_f1_macro']:.4f} (test F1 reproduced: {test['test_f1_macro']:.4f})"
    if not apply:
        return f"dry run: {summary}"
    for key, value in val.items():
        client.log_metric(v.run_id, key, value)
    client.set_tag(v.run_id, "val_metrics_source", "src.backfill_val_metrics")
    return f"logged: {summary}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backfill val_* metrics on deep model versions.")
    parser.add_argument("--versions", nargs="+", default=None, help="Versions to process (default: all)")
    parser.add_argument("--apply", action="store_true", help="Write the metrics (default: dry run)")
    args = parser.parse_args(argv)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set. Check your .env file.")
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()

    split_md5 = DatasetLoader().fingerprint()["split_manifest_md5"]
    versions = args.versions or sorted(
        (str(v.version) for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'")), key=int
    )
    failed = False
    for version in versions:
        try:
            result = backfill_version(client, version, split_md5, args.apply)
        except Exception as e:  # keep going; report at the end
            logger.exception("v%s failed", version)
            result = f"ERROR: {e}"
        failed |= result.startswith(("ERROR", "REFUSED"))
        print(f"v{version}: {result}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
