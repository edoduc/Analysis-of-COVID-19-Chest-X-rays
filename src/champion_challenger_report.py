"""
Compare newly registered versions of the served model (challengers) with the
version behind '@champion', and write a Markdown report.

Read-only: it never moves an alias. Promotion stays a human decision
(see src/promote_model.py). The comparison uses validation F1 only
(val_f1_macro, or colab_val_f1_macro for Colab-trained models), and only
between versions evaluated on the same split manifest.

Usage:
    uv run python -m src.champion_challenger_report --versions 7 8
    uv run python -m src.champion_challenger_report            # latest version only
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import mlflow

from src.config import REPORTS_DIR
from src.serving.registry import CHAMPION_ALIAS, REGISTERED_MODEL

load_dotenv()

REPORT_DIR = REPORTS_DIR / "model_reports"
# A challenger must beat the champion's validation F1 by at least this much.
DEFAULT_MIN_GAIN = 0.005


@dataclass
class VersionSummary:
    version: str
    family: str
    features: str
    split: str
    val_f1: float | None
    test_f1: float | None
    serving_f1: float | None


def summarize(client: mlflow.MlflowClient, version: str) -> VersionSummary:
    v = client.get_model_version(REGISTERED_MODEL, version)
    metrics = client.get_run(v.run_id).data.metrics if v.run_id else {}
    return VersionSummary(
        version=str(v.version),
        family=v.tags.get("model_family", "?"),
        features=v.tags.get("features", "-"),
        split=v.tags.get("split_manifest_md5", "?"),
        val_f1=metrics.get("val_f1_macro", metrics.get("colab_val_f1_macro")),
        test_f1=metrics.get("test_f1_macro"),
        serving_f1=metrics.get("serving_test_f1_macro"),
    )


def verdict(challenger: VersionSummary, champion: VersionSummary | None, min_gain: float) -> str:
    if champion is None:
        return "NO CHAMPION: nothing to compare with; consider promoting a first version."
    if challenger.version == champion.version:
        return "IS CHAMPION: this version is already served."
    if challenger.split != champion.split:
        return "NOT COMPARABLE: evaluated on a different split manifest."
    if challenger.val_f1 is None or champion.val_f1 is None:
        return "NOT COMPARABLE: validation F1 missing on one side."
    gain = challenger.val_f1 - champion.val_f1
    if gain >= min_gain:
        return f"BETTER: +{gain:.4f} validation F1. Promotion candidate."
    return f"NOT BETTER: {gain:+.4f} validation F1 (needs +{min_gain:.4f})."


def _fmt(x: float | None) -> str:
    return f"{x:.4f}" if x is not None else "-"


def render(challengers: list[VersionSummary], champion: VersionSummary | None, min_gain: float) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Champion vs challenger: {REGISTERED_MODEL}",
        "",
        f"Generated {now}. Compared on validation F1 (macro); test and serving F1 are shown for information only.",
        "",
        "| role | version | family | features | val_f1 | test_f1 | serving_f1 | split |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = ([("champion", champion)] if champion else []) + [("challenger", c) for c in challengers]
    for role, s in rows:
        lines.append(
            f"| {role} | v{s.version} | {s.family} | {s.features} | {_fmt(s.val_f1)} | "
            f"{_fmt(s.test_f1)} | {_fmt(s.serving_f1)} | {s.split[:8]} |"
        )
    lines += ["", "## Verdicts", ""]
    for c in challengers:
        lines.append(f"- **v{c.version}** ({c.family}): {verdict(c, champion, min_gain)}")
    better = [c for c in challengers if verdict(c, champion, min_gain).startswith("BETTER")]
    if better:
        best = max(better, key=lambda c: c.val_f1 or 0.0)
        lines += [
            "",
            "To promote the best one (a human decision):",
            "",
            f"    uv run python -m src.promote_model --version {best.version}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--versions", nargs="+", default=None, help="Challenger versions (default: latest)")
    parser.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set. Check your .env file.")
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()

    versions = args.versions
    if not versions:
        all_versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
        if not all_versions:
            raise SystemExit(f"No version of '{REGISTERED_MODEL}' is registered yet.")
        versions = [str(max(int(v.version) for v in all_versions))]

    champion_version = client.get_registered_model(REGISTERED_MODEL).aliases.get(CHAMPION_ALIAS)
    champion = summarize(client, str(champion_version)) if champion_version else None
    challengers = [summarize(client, str(v)) for v in sorted(set(versions), key=int)]

    report = render(challengers, champion, args.min_gain)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = args.output_dir / f"champion_challenger_{stamp}_v{'-'.join(c.version for c in challengers)}.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report written to {path}")
    return path


if __name__ == "__main__":
    main()
