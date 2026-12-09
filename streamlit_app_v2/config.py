from __future__ import annotations

import json
import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
DEMO_DIR = ROOT_DIR / "data" / "demo_samples"
PROJECT_CONFIG_PATH = ROOT_DIR / "config.json"
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))


def load_project_config() -> dict:
    with PROJECT_CONFIG_PATH.open(encoding="utf-8") as config_file:
        return json.load(config_file)