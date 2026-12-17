"""
Ablation experiment runner for classical machine learning models.
Executes systematic feature set combinations with secure process management.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from src.config import PROJECT_ROOT
from src.logger import get_logger

logger = get_logger(__name__)


def get_all_combinations(feature_list: Sequence[str]) -> list[tuple[str, ...]]:
    """
    Generates all non-empty subsets of the provided features (solos, pairs, etc.).
    """
    all_combinations: list[tuple[str, ...]] = []
    for r in range(1, len(feature_list) + 1):
        all_combinations.extend(itertools.combinations(feature_list, r))
    return all_combinations


def run_ablation_study(
    models: Sequence[str] = ("rf", "svm"),
    features: Sequence[str] = ("stats", "lbp", "hog"),
    exp_name: str | None = None,
    min_val_f1: float | None = None,
    features_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
) -> None:
    """
    Runs automated grid of training runs using secure subprocess execution.
    """
    train_script = PROJECT_ROOT / "src" / "train_ml.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Training script not found: {train_script}")

    combinations = get_all_combinations(features)
    total_runs = len(combinations) * len(models)
    logger.info("Starting ablation study: %d runs (%d models x %d feature sets)", total_runs, len(models), len(combinations))

    current_run = 1
    for model in models:
        for combo in combinations:
            combo_name = "_".join(combo)
            logger.info(
                "[%d/%d] Launching %s with features: %s",
                current_run,
                total_runs,
                model.upper(),
                combo_name,
            )

            # Secure execution: shell=False, sys.executable ensures same virtualenv
            cmd = [
                sys.executable,
                str(train_script),
                "--model",
                model,
                "--features",
                *combo,
            ]
            if exp_name is not None:
                cmd += ["--exp_name", exp_name]
            if features_dir is not None:
                cmd += ["--features-dir", str(features_dir)]
            if processed_dir is not None:
                cmd += ["--processed-dir", str(processed_dir)]
            if min_val_f1 is not None:
                cmd += ["--min-val-f1", str(min_val_f1)]

            start_time = time.time()
            try:
                subprocess.run(cmd, check=True)
                elapsed = time.time() - start_time
                logger.info(
                    "Finished %s with %s in %.1f seconds.",
                    model.upper(),
                    combo_name,
                    elapsed,
                )
            except subprocess.CalledProcessError as e:
                logger.error("Run %d (%s with %s) failed with return code %s", current_run, model, combo_name, e.returncode)

            current_run += 1

    logger.info("All ablation experiments completed. Inspect results in MLflow.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run systematic feature ablation experiments.")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["rf", "svm"],
        help="Models to test (choices: rf, svm, xgb)",
    )
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=["stats", "lbp", "hog"],
        help="Available feature sets to combine",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="MLflow experiment (default: the one of the features' data variant, see src/config.py)",
    )
    parser.add_argument(
        "--min-val-f1",
        type=float,
        default=None,
        help="Registration threshold passed to train_ml (default: from config.json)",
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
    args = parser.parse_args()

    run_ablation_study(
        models=args.models,
        features=args.features,
        exp_name=args.exp_name,
        min_val_f1=args.min_val_f1,
        features_dir=args.features_dir,
        processed_dir=args.processed_dir,
    )


if __name__ == "__main__":
    main()
