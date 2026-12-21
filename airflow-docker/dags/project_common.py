"""Shared paths and Assets for the project's DAGs (not a DAG itself)."""

from __future__ import annotations

import os
import shlex

from airflow.sdk import Asset

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/project")
PROJECT_PYTHON = os.environ.get("PROJECT_PYTHON", "/opt/project-venv/bin/python")

# DVC pointers whose change means "the training data changed".
DATA_DVC_FILES = ("data/splits.csv.dvc", "data/processed.dvc", "data/features.dvc")
CHECKPOINT_SUFFIXES = (".pt", ".pth")
REGISTERED_MODEL = "covid_xray_classifier"

# Asset events emitted by change_detector, consumed by the pipelines.
TRAINING_DATA = Asset(name="covid_xray_training_data", uri="file:///opt/project/data")
DEEP_CHECKPOINTS = Asset(name="deep_model_checkpoints", uri="file:///opt/project/models")
MODEL_REGISTRY = Asset(name="mlflow_registry_covid_xray_classifier", uri="mlflow://registry/covid_xray_classifier")


def project_cmd(*args: str) -> str:
    """Shell command running the project's Python (3.12 venv) from the repo root."""
    return f"cd {shlex.quote(PROJECT_DIR)} && {shlex.quote(PROJECT_PYTHON)} " + " ".join(
        shlex.quote(a) for a in args
    )


def collect_from_events(triggering_asset_events, key: str) -> list[str]:
    """Union of extra[key] lists over every asset event that triggered this run."""
    items: set[str] = set()
    for events in (triggering_asset_events or {}).values():
        for event in events:
            items.update(str(x) for x in (event.extra or {}).get(key, []))
    return sorted(items)
