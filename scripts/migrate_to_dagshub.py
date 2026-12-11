"""
Migrate local MLflow SQLite runs, artifacts, registered models, and aliases to DagsHub.

Features:
- Reads directly from local SQLite database (sqlite:///mlflow.db) and disk artifacts (mlartifacts/).
- Connects to remote DagsHub MLflow server using credentials from .env.
- Migrates experiments, runs, parameters, metrics, tags, and run artifacts.
- Migrates registered models and all versions in exact order (v1..vN) with model files and tags.
- Re-applies model aliases (@champion, @candidate).
- Resumable and idempotent: skips experiments, runs, and versions that have already been migrated.
- Automatic retries on upload to handle transient network hiccups gracefully.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import mlflow
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("migrate_mlflow")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "mlflow.db"
ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"

ACTIVE_EXPERIMENT_NAMES = ["Deep_Model_Registry", "XRay_Ablation_Study", "XRay_NoMask_ML"]


def find_model_dir(source: str) -> Path | None:
    sub = source.replace("models:/", "").replace("mlflow-artifacts:/", "")
    candidates = [
        ARTIFACTS_DIR / sub,
        ARTIFACTS_DIR / "models" / sub,
        ARTIFACTS_DIR / "4" / "models" / sub,
        ARTIFACTS_DIR / "5" / "models" / sub,
        ARTIFACTS_DIR / sub.lstrip("/"),
        ARTIFACTS_DIR / sub / "artifacts",
        ARTIFACTS_DIR / "models" / sub / "artifacts",
        ARTIFACTS_DIR / "4" / "models" / sub / "artifacts",
        ARTIFACTS_DIR / "5" / "models" / sub / "artifacts",
    ]
    for c in candidates:
        if (c / "MLmodel").exists():
            return c
    return None


def get_dir_size_mb(path: Path) -> float:
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total_bytes / (1024 * 1024)


def retry_log_artifacts(client: MlflowClient, run_id: str, local_dir: Path, artifact_path: str | None = None, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            client.log_artifacts(run_id, str(local_dir), artifact_path=artifact_path)
            return
        except Exception as exc:
            logger.warning("Upload attempt %d/%d failed: %s", attempt, max_retries, exc)
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)


def chunk_list(items: list[Any], chunk_size: int = 500):
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def main():
    load_dotenv(PROJECT_ROOT / ".env")
    dest_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not dest_uri:
        logger.error("MLFLOW_TRACKING_URI is not set in .env")
        sys.exit(1)

    logger.info("Connecting to DagsHub MLflow at %s ...", dest_uri)
    dest_client = MlflowClient(tracking_uri=dest_uri)

    if not DB_PATH.exists():
        logger.error("Local sqlite db not found at %s", DB_PATH)
        sys.exit(1)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # -------------------------------------------------------------
    # 1. Map or create destination experiments
    # -------------------------------------------------------------
    logger.info("=== ÉTAPE 1 : Migration des expériences ===")
    existing_dest_exps = {e.name: e.experiment_id for e in dest_client.search_experiments()}

    exp_map: dict[int, str] = {}  # local_exp_id -> dest_exp_id
    cur.execute("SELECT experiment_id, name FROM experiments WHERE name IN (?, ?, ?)", tuple(ACTIVE_EXPERIMENT_NAMES))
    for local_id, name in cur.fetchall():
        if name in existing_dest_exps:
            dest_id = existing_dest_exps[name]
            logger.info("Expérience '%s' déjà existante sur DagsHub (ID %s)", name, dest_id)
        else:
            dest_id = dest_client.create_experiment(name)
            logger.info("Création de l'expérience '%s' sur DagsHub (ID %s)", name, dest_id)
        exp_map[local_id] = dest_id

    # -------------------------------------------------------------
    # 2. Identify all runs to migrate (active runs + runs needed by model versions)
    # -------------------------------------------------------------
    logger.info("=== ÉTAPE 2 : Migration des runs et métriques ===")
    cur.execute(
        """
        SELECT r.run_uuid, r.experiment_id, r.name, r.start_time, r.end_time, r.status
        FROM runs r
        WHERE (r.lifecycle_stage = 'active' AND r.experiment_id IN (3, 4, 5))
           OR r.run_uuid IN (SELECT DISTINCT run_id FROM model_versions)
        ORDER BY r.start_time ASC
        """
    )
    runs_to_migrate = cur.fetchall()
    logger.info("Total de %d runs à synchroniser vers DagsHub", len(runs_to_migrate))

    # Indexer les runs déjà existants sur la destination via le tag original_run_id
    run_map: dict[str, str] = {}  # local_run_uuid -> dest_run_id
    for local_exp_id, dest_exp_id in exp_map.items():
        dest_runs = dest_client.search_runs(dest_exp_id, max_results=1000)
        for dr in dest_runs:
            orig = dr.data.tags.get("original_run_id")
            if orig:
                run_map[orig] = dr.info.run_id

    logger.info("Runs déjà présents sur DagsHub : %d/%d", len(run_map), len(runs_to_migrate))

    for idx, (run_uuid, local_exp_id, name, start_time, end_time, status) in enumerate(runs_to_migrate, 1):
        if run_uuid in run_map:
            continue

        dest_exp_id = exp_map.get(local_exp_id)
        if not dest_exp_id:
            dest_exp_id = exp_map[3]

        run_name = name or f"run_{run_uuid[:8]}"
        start_ts = start_time if start_time else int(time.time() * 1000)

        logger.info("[%d/%d] Création run '%s' (%s)", idx, len(runs_to_migrate), run_name, run_uuid[:8])
        dest_run = dest_client.create_run(
            experiment_id=dest_exp_id,
            run_name=run_name,
            start_time=start_ts,
            tags={"original_run_id": run_uuid},
        )
        dest_run_id = dest_run.info.run_id
        run_map[run_uuid] = dest_run_id

        # Params
        cur.execute("SELECT key, value FROM params WHERE run_uuid = ?", (run_uuid,))
        params = [Param(k, str(v)) for k, v in cur.fetchall()]

        # Tags
        cur.execute("SELECT key, value FROM tags WHERE run_uuid = ?", (run_uuid,))
        tags = []
        for k, v in cur.fetchall():
            if not k.startswith("mlflow.runName"):
                tags.append(RunTag(k, str(v)))

        # Metrics
        cur.execute("SELECT key, value, timestamp, step FROM metrics WHERE run_uuid = ? ORDER BY step ASC", (run_uuid,))
        metrics = [Metric(k, float(v), int(ts), int(st)) for k, v, ts, st in cur.fetchall()]

        for chunk in chunk_list(params, 500):
            dest_client.log_batch(dest_run_id, params=chunk)
        for chunk in chunk_list(tags, 500):
            dest_client.log_batch(dest_run_id, tags=chunk)
        for chunk in chunk_list(metrics, 500):
            dest_client.log_batch(dest_run_id, metrics=chunk)

        # Run-level artifacts
        candidates = [
            ARTIFACTS_DIR / str(local_exp_id) / run_uuid / "artifacts",
            ARTIFACTS_DIR / run_uuid / "artifacts",
        ]
        for c in candidates:
            if c.exists() and any(c.iterdir()):
                logger.info("  Téléversement artefacts run (%s MB)...", f"{get_dir_size_mb(c):.2f}")
                retry_log_artifacts(dest_client, dest_run_id, c)
                break

        end_ts = end_time if end_time else int(time.time() * 1000)
        dest_client.set_terminated(dest_run_id, status=status or "FINISHED", end_time=end_ts)

    # -------------------------------------------------------------
    # 3. Migrate Registered Models, Versions & Artifacts
    # -------------------------------------------------------------
    logger.info("=== ÉTAPE 3 : Migration des modèles enregistrés et des versions ===")
    cur.execute("SELECT DISTINCT name FROM registered_models ORDER BY name")
    registered_models = [r[0] for r in cur.fetchall()]

    for model_name in registered_models:
        cur.execute("SELECT description FROM registered_models WHERE name = ?", (model_name,))
        desc_row = cur.fetchone()
        model_desc = desc_row[0] if desc_row else ""

        try:
            dest_client.get_registered_model(model_name)
            logger.info("Modèle enregistré '%s' déjà existant sur DagsHub", model_name)
        except Exception:
            dest_client.create_registered_model(model_name, description=model_desc)
            logger.info("Création du modèle enregistré '%s' sur DagsHub", model_name)

        existing_mvs = dest_client.search_model_versions(f"name='{model_name}'", max_results=1000)
        existing_versions = {int(mv.version) for mv in existing_mvs}
        logger.info("Modèle '%s' : %d versions déjà présentes sur DagsHub", model_name, len(existing_versions))

        cur.execute(
            """
            SELECT version, source, run_id, description, status
            FROM model_versions
            WHERE name = ?
            ORDER BY CAST(version AS INTEGER) ASC
            """,
            (model_name,),
        )
        source_mvs = cur.fetchall()

        for version_str, source, orig_run_id, mv_desc, mv_status in source_mvs:
            v_int = int(version_str)
            if v_int in existing_versions:
                logger.info("Version %d de '%s' déjà présente sur DagsHub, ignorée.", v_int, model_name)
                continue

            local_model_dir = find_model_dir(source)
            if not local_model_dir:
                logger.error("Dossier introuvable pour %s v%d (source: %s)", model_name, v_int, source)
                continue

            dest_run_id = run_map.get(orig_run_id)
            if not dest_run_id:
                logger.warning("Pas de run mappé pour original_run_id %s ; création d'un run fallback", orig_run_id)
                fallback_run = dest_client.create_run(exp_map[3], run_name=f"fallback_run_{model_name}_v{v_int}")
                dest_run_id = fallback_run.info.run_id
                run_map[orig_run_id] = dest_run_id

            size_mb = get_dir_size_mb(local_model_dir)
            artifact_subpath = f"models/v{v_int}"
            logger.info(
                "Téléversement %s v%d (%0.2f MB) vers run %s/%s...",
                model_name,
                v_int,
                size_mb,
                dest_run_id[:8],
                artifact_subpath,
            )
            retry_log_artifacts(dest_client, dest_run_id, local_model_dir, artifact_path=artifact_subpath)

            dest_run_info = dest_client.get_run(dest_run_id).info
            new_source = f"{dest_run_info.artifact_uri}/{artifact_subpath}"

            cur.execute("SELECT key, value FROM model_version_tags WHERE name = ? AND version = ?", (model_name, version_str))
            tags = {k: v for k, v in cur.fetchall()}

            new_mv = dest_client.create_model_version(
                name=model_name,
                source=new_source,
                run_id=dest_run_id,
                tags=tags,
                description=mv_desc or "",
            )
            logger.info("Version %s de '%s' enregistrée avec succès sur DagsHub.", new_mv.version, model_name)

    # -------------------------------------------------------------
    # 4. Migrate Registered Model Aliases
    # -------------------------------------------------------------
    logger.info("=== ÉTAPE 4 : Migration des alias (@champion, @candidate) ===")
    cur.execute("SELECT alias, version, name FROM registered_model_aliases")
    aliases = cur.fetchall()

    for alias, version, model_name in aliases:
        logger.info("Attribution alias '@%s' -> version %s sur '%s'...", alias, version, model_name)
        dest_client.set_registered_model_alias(model_name, alias, str(version))

    # -------------------------------------------------------------
    # 5. Verification
    # -------------------------------------------------------------
    logger.info("=== ÉTAPE 5 : Vérification de l'état final sur DagsHub ===")
    for model_name in registered_models:
        mvs = dest_client.search_model_versions(f"name='{model_name}'", max_results=1000)
        rm = dest_client.get_registered_model(model_name)
        logger.info("Modèle '%s' : %d versions sur DagsHub. Alias actifs : %s", model_name, len(mvs), rm.aliases)

    logger.info("🎉 MIGRATION VERS DAGSHUB COMPLÉTÉE AVEC SUCCÈS !")


if __name__ == "__main__":
    main()
