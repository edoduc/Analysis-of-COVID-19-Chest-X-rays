"""
List the versions of the served model and choose which one the API serves.

Promotion is a deliberate human decision: nothing moves '@champion' automatically.
Compare versions on validation (val_f1_macro / colab_val_f1_macro), not on test.

Usage:
    uv run python -m src.promote_model --list
    uv run python -m src.promote_model --version 3            # moves @champion to v3
    uv run python -m src.promote_model --version 3 --alias staging
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
import mlflow

from src.serving.registry import CHAMPION_ALIAS, REGISTERED_MODEL

load_dotenv()

COLUMNS = ("version", "aliases", "family", "features", "val_f1", "test_f1", "serving_f1", "split")


def describe_versions(client: mlflow.MlflowClient) -> list[dict[str, str]]:
    aliases: dict[str, list[str]] = {}
    for alias, version in client.get_registered_model(REGISTERED_MODEL).aliases.items():
        aliases.setdefault(str(version), []).append(alias)

    rows = []
    for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'"):
        metrics = client.get_run(v.run_id).data.metrics if v.run_id else {}
        val_f1 = metrics.get("val_f1_macro", metrics.get("colab_val_f1_macro"))
        rows.append({
            "version": str(v.version),
            "aliases": ",".join(sorted(aliases.get(str(v.version), []))) or "-",
            "family": v.tags.get("model_family", "?"),
            "features": v.tags.get("features", "-"),
            "val_f1": f"{val_f1:.4f}" if val_f1 is not None else "-",
            "test_f1": f"{metrics['test_f1_macro']:.4f}" if "test_f1_macro" in metrics else "-",
            "serving_f1": f"{metrics['serving_test_f1_macro']:.4f}" if "serving_test_f1_macro" in metrics else "-",
            "split": v.tags.get("split_manifest_md5", "?")[:8],
        })
    return sorted(rows, key=lambda r: int(r["version"]))


def print_table(rows: list[dict[str, str]]) -> None:
    if not rows:
        print(f"No version of '{REGISTERED_MODEL}' is registered yet.")
        return
    widths = {c: max([len(c)] + [len(r[c]) for r in rows]) for c in COLUMNS}
    print("  ".join(c.ljust(widths[c]) for c in COLUMNS))
    for r in rows:
        print("  ".join(r[c].ljust(widths[c]) for c in COLUMNS))


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Inspect and promote versions of '{REGISTERED_MODEL}'.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List the registered versions")
    group.add_argument("--version", type=str, help="Version to point the alias to")
    parser.add_argument("--alias", default=CHAMPION_ALIAS, help=f"Alias to move (default: {CHAMPION_ALIAS})")
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set. Check your .env file.")
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()

    if args.list:
        print_table(describe_versions(client))
        return

    client.get_model_version(REGISTERED_MODEL, args.version)  # fails clearly if it doesn't exist
    client.set_registered_model_alias(REGISTERED_MODEL, args.alias, args.version)
    print(f"{REGISTERED_MODEL}@{args.alias} -> version {args.version}. Restart the API to serve it.")


if __name__ == "__main__":
    main()
