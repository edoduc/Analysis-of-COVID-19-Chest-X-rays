"""
Registers each new deep learning checkpoint (*.pt / *.pth under models/) in MLflow.

Triggered by the `deep_model_checkpoints` Asset (change_detector), or manually
with the `checkpoints` param (paths relative to the repo root).
The architecture is the checkpoint's folder: models/<arch>/file.pt, with <arch>
one of custom_cnn, resnet50, mobilenet. A model trained without lung masks goes
in a no_mask subfolder, models/<arch>/no_mask/file.pt: it is then evaluated on
data/processed_no_mask and logged to the XRay_NoMask experiment (else
data/processed and XRay_Masked). Each checkpoint is scored on the test and
validation splits and registered with the alias 'candidate' by
src.register_model; an already registered checkpoint (same weights, split,
variant) is skipped.
"""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import Param, dag, task

from project_common import DEEP_CHECKPOINTS, collect_from_events, project_cmd


@dag(
    dag_id="register_new_deep_checkpoints",
    schedule=[DEEP_CHECKPOINTS],
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["registry", "deep-learning"],
    params={"checkpoints": Param([], type="array", description="Manual run: e.g. models/resnet50/new.pt")},
    doc_md=__doc__,
)
def register_new_deep_checkpoints():
    @task
    def checkpoints_to_register(triggering_asset_events=None, params=None) -> list[str]:
        paths = sorted(set(params["checkpoints"]) | set(collect_from_events(triggering_asset_events, "checkpoints")))
        print(f"Checkpoints to register: {paths}")
        return paths

    # One at a time: each one runs a full CPU inference pass over the test split.
    @task.bash(max_active_tis_per_dag=1)
    def register(checkpoint: str) -> str:
        return project_cmd("-m", "src.register_model", "--checkpoint", checkpoint)

    register.expand(checkpoint=checkpoints_to_register())


register_new_deep_checkpoints()
