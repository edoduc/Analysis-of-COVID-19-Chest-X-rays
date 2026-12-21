"""
Retrains the classical ML models when the training data changes.

Triggered by the `covid_xray_training_data` Asset (change_detector), or manually.
1. `dvc pull` the split manifest and the features, so the workspace matches the
   committed .dvc pointers.
2. One train_ml task per model config, in parallel. train_ml logs each run to
   MLflow and registers the model only if val_f1_macro clears the threshold in
   config.json; change_detector then sees the new version and the
   champion_challenger_report DAG runs.
"""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import Param, dag, task

from project_common import TRAINING_DATA, project_cmd

# The combinations documented in DEVELOPER.md.
DEFAULT_MODELS = [
    {"model": "rf", "features": ["stats", "hog"]},
    {"model": "svm", "features": ["stats", "lbp", "hog"]},
    {"model": "xgb", "features": ["stats", "lbp"]},
]


@dag(
    dag_id="ml_retrain_on_data_change",
    schedule=[TRAINING_DATA],
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["training", "classical-ml"],
    params={"models": Param(DEFAULT_MODELS, type="array", description="Model / feature combinations to train")},
    doc_md=__doc__,
)
def ml_retrain_on_data_change():
    @task.bash(retries=2)
    def dvc_pull() -> str:
        return project_cmd("-m", "dvc", "pull", "data/splits.csv.dvc", "data/features.dvc")

    @task
    def model_configs(params=None) -> list[dict]:
        return list(params["models"])

    @task.bash
    def train(cfg: dict) -> str:
        return project_cmd("-m", "src.train_ml", "--model", cfg["model"], "--features", *cfg["features"])

    configs = model_configs()
    dvc_pull() >> configs
    train.expand(cfg=configs)


ml_retrain_on_data_change()
