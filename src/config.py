"""
Centralized Configuration and Path Management.
Provides single-source-of-truth constants and configuration loading.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# Project Root Directory (always relative to this file)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard Directory Structure
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "COVID-19_Radiography_Dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
# Single source of truth for train/val/test membership (DVC-tracked).
# Read it only through src.data_loader.DatasetLoader.
SPLITS_FILE = DATA_DIR / "splits.csv"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Data variants: lung-masked images, or the raw images without mask (what the
# API receives). Every MLflow run, ML or DL, goes to the experiment of its variant.
MASKED = "masked"
NO_MASK = "no_mask"
DATA_VARIANTS = (MASKED, NO_MASK)
EXPERIMENTS = {MASKED: "XRay_Masked", NO_MASK: "XRay_NoMask"}
PROCESSED_DIRS = {MASKED: PROCESSED_DATA_DIR, NO_MASK: DATA_DIR / "processed_no_mask"}
FEATURES_DIRS = {MASKED: FEATURES_DIR, NO_MASK: DATA_DIR / "features_no_mask"}


def data_variant_of(path: Path | str) -> str:
    """The variant a data or model folder belongs to: 'no_mask' if it is named *no_mask."""
    return NO_MASK if Path(path).name.lower().endswith(NO_MASK) else MASKED

# Standard Default Dataset Classes
DEFAULT_CLASSES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia",
]

DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.json"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """
    Safely load project configuration from JSON with fallback defaults.

    :param config_path: Optional path to configuration file. Defaults to PROJECT_ROOT / 'config.json'.
    :return: Configuration dictionary.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_FILE

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        return {
            "image_size": 299,
            "model_image_size": 224,
            "paths": {
                "raw_data_dir": "data/raw/COVID-19_Radiography_Dataset",
            },
            "feature_extraction": {
                "lbp": {"radius": 3, "method": "uniform"},
                "hog": {
                    "hog_image_size": [160, 160],
                    "orientations": 9,
                    "pixels_per_cell": [32, 32],
                    "cells_per_block": [2, 2],
                    "block_norm": "L2-Hys",
                },
            },
            "models": {
                "seed": 42,
                "test_size": 0.2,
                "svm": {"kernel": "rbf", "class_weight": "balanced", "random_state": 42},
                "rf": {"n_estimators": 100, "class_weight": "balanced", "random_state": 42},
                "xgb": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 4, "random_state": 42},
            },
        }

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
