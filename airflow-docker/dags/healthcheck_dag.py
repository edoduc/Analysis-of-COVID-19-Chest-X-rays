"""Minimal DAG to confirm the Airflow stack schedules and runs tasks."""

from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="healthcheck",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["setup"],
)
def healthcheck():
    @task
    def ping() -> str:
        import platform

        return f"Airflow worker OK on Python {platform.python_version()}"

    @task
    def report(message: str) -> None:
        print(message)

    report(ping())


healthcheck()
