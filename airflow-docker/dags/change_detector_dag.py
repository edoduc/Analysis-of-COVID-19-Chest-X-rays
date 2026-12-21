"""
Polls the project every 5 minutes and emits an Asset event when something changed:

- training data: the md5s in the DVC pointers (DATA_DVC_FILES) changed
- deep checkpoints: a new or replaced *.pt / *.pth file appeared under models/
- model registry: a new version of covid_xray_classifier was registered in MLflow

The last seen state lives in Airflow Variables (detector_*). The first run only
records a baseline, so existing data, files and versions trigger nothing.
A check with nothing new is "skipped" and emits no event.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from airflow.exceptions import AirflowSkipException
from airflow.sdk import Variable, dag, task

from project_common import (
    CHECKPOINT_SUFFIXES,
    DATA_DVC_FILES,
    DEEP_CHECKPOINTS,
    MODEL_REGISTRY,
    PROJECT_DIR,
    PROJECT_PYTHON,
    REGISTERED_MODEL,
    TRAINING_DATA,
)

# A checkpoint must be unchanged for this long before it counts: a file still being copied,
# or the best checkpoint train_cnn rewrites after each improving epoch, is not final yet.
CHECKPOINT_STABLE_SECONDS = 600


def _load_state(key: str):
    raw = Variable.get(key, default=None)
    return None if raw is None else json.loads(raw)


def _save_state(key: str, value) -> None:
    Variable.set(key, json.dumps(value, sort_keys=True))


@dag(
    dag_id="change_detector",
    schedule="*/5 * * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["detector"],
    doc_md=__doc__,
)
def change_detector():
    @task(outlets=[TRAINING_DATA])
    def detect_data_change(*, outlet_events):
        state = {}
        for rel in DATA_DVC_FILES:
            path = Path(PROJECT_DIR) / rel
            state[rel] = path.read_text(encoding="utf-8") if path.exists() else None
        previous = _load_state("detector_data_dvc")
        if previous is None:
            _save_state("detector_data_dvc", state)
            raise AirflowSkipException("Baseline recorded for the DVC data pointers.")
        changed = sorted(k for k in state if state[k] != previous.get(k))
        if not changed:
            raise AirflowSkipException("Training data unchanged.")
        _save_state("detector_data_dvc", state)
        outlet_events[TRAINING_DATA].extra = {"changed_dvc_files": changed}
        print(f"Training data changed: {changed}")

    @task(outlets=[DEEP_CHECKPOINTS])
    def detect_new_checkpoints(*, outlet_events):
        root = Path(PROJECT_DIR)
        now = time.time()
        state = {}
        for path in (root / "models").rglob("*"):
            if path.suffix.lower() in CHECKPOINT_SUFFIXES and path.is_file():
                st = path.stat()
                if now - st.st_mtime >= CHECKPOINT_STABLE_SECONDS:
                    state[path.relative_to(root).as_posix()] = f"{st.st_size}:{st.st_mtime_ns}"
        previous = _load_state("detector_checkpoints")
        if previous is None:
            _save_state("detector_checkpoints", state)
            raise AirflowSkipException(f"Baseline recorded: {len(state)} existing checkpoint(s).")
        new = sorted(p for p, sig in state.items() if previous.get(p) != sig)
        # Keep deleted files out of the state so a re-added file counts as new.
        _save_state("detector_checkpoints", state)
        if not new:
            raise AirflowSkipException("No new checkpoint.")
        outlet_events[DEEP_CHECKPOINTS].extra = {"checkpoints": new}
        print(f"New checkpoint(s): {new}")

    @task(outlets=[MODEL_REGISTRY])
    def detect_new_registered_versions(*, outlet_events):
        # MLflow lives in the project venv, not in Airflow's own interpreter.
        script = (
            "import json, mlflow; "
            f"vs = mlflow.MlflowClient().search_model_versions(\"name='{REGISTERED_MODEL}'\"); "
            "print(json.dumps(sorted(int(v.version) for v in vs)))"
        )
        out = subprocess.run(
            [PROJECT_PYTHON, "-c", script], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
        ).stdout
        versions = json.loads(out.strip().splitlines()[-1])
        latest = max(versions, default=0)
        previous = _load_state("detector_registry_latest_version")
        if previous is None:
            _save_state("detector_registry_latest_version", latest)
            raise AirflowSkipException(f"Baseline recorded: latest version is v{latest}.")
        new = [str(v) for v in versions if v > previous]
        if not new:
            raise AirflowSkipException(f"No version newer than v{previous}.")
        _save_state("detector_registry_latest_version", latest)
        outlet_events[MODEL_REGISTRY].extra = {"versions": new}
        print(f"New registered version(s): {new}")

    detect_data_change()
    detect_new_checkpoints()
    detect_new_registered_versions()


change_detector()
