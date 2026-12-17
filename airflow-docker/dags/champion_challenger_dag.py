"""
Compares newly registered versions of covid_xray_classifier with '@champion'.

Triggered by the `mlflow_registry_covid_xray_classifier` Asset (change_detector
sees a new version, whether registered by Airflow, Colab or by hand), or
manually with the `versions` param (empty = latest version).
Writes a Markdown report to reports/model_reports/ and prints it in the task log.
Read-only: promotion stays a human decision (src/promote_model.py).
"""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import Param, dag, task

from project_common import MODEL_REGISTRY, collect_from_events, project_cmd


@dag(
    dag_id="champion_challenger_report",
    schedule=[MODEL_REGISTRY],
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["registry", "report"],
    params={"versions": Param([], type="array", description="Manual run: versions to compare, e.g. [\"7\"]")},
    doc_md=__doc__,
)
def champion_challenger_report():
    @task
    def challenger_versions(triggering_asset_events=None, params=None) -> list[str]:
        versions = set(params["versions"]) | set(collect_from_events(triggering_asset_events, "versions"))
        return sorted(versions, key=int)

    @task.bash
    def report(versions: list[str]) -> str:
        args = ["--versions", *versions] if versions else []
        return project_cmd("-m", "src.champion_challenger_report", *args)

    report(challenger_versions())


champion_challenger_report()
