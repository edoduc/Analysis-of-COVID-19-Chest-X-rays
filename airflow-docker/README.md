# Airflow orchestration

Airflow 3.4.1 (CeleryExecutor) with the repo mounted at `/opt/project`. Project
tasks run in a separate Python 3.12 venv (`/opt/project-venv`, see `Dockerfile`),
so Airflow's own dependencies never clash with the project's.

```powershell
docker compose up -d --build     # first time, or after changing Dockerfile / requirements-api.txt
docker compose down
```

UI: http://localhost:8081 (`airflow` / `airflow`). Port set by `AIRFLOW_HOST_PORT` in `.env`.
MLflow / DagsHub credentials come from the repo's `../.env`, DVC credentials from `../.dvc/config.local`.

## DAGs

| DAG | Runs | Does |
| --- | --- | --- |
| `change_detector` | every 5 min | Emits an Asset event when the DVC data pointers change, a new `*.pt`/`*.pth` appears under `models/` (unchanged for 10 min), or a new `covid_xray_classifier` version is registered. First run records a baseline only. |
| `ml_retrain_on_data_change` | on data change | `dvc pull` splits + features, then `train_ml` for rf / svm / xgb in parallel (combinations editable in the trigger form). |
| `register_new_deep_checkpoints` | on new checkpoint | `src.register_model --checkpoint <file>` for each one. Architecture = folder name: `models/<custom_cnn\|resnet50\|mobilenet>/x.pt`; a model trained without lung masks goes in `models/<arch>/no_mask/x.pt` (evaluated on `data/processed_no_mask`, logged to `XRay_NoMask`; others to `XRay_Masked`). Already registered weights are skipped. |
| `champion_challenger_report` | on new registry version | Compares new versions with `@champion` on validation F1 and writes `reports/model_reports/*.md`. Never promotes: run `src.promote_model` yourself. |
| `healthcheck` | manual | Checks that the worker runs tasks. |

Chain: data change → retrain → (new versions registered) → report. New checkpoint → register → report.

Detector state is in Airflow Variables `detector_*`; delete one to re-baseline that check.
