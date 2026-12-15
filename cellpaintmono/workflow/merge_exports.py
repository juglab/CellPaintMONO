"""Merge per-task CellProfiler exports of one series and validate the joins.

Usage:
    python -m cellpaintmono.workflow.merge_exports --output merged fov_1 fov_2 ...
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .exports import merge_exports, read_export, validate_joins, write_export

EXPERIMENT_WIDE_PREFIX = "ImageQuality_"


def drop_experiment_wide_values(
    experiment: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Remove `ImageQuality_*` keys from `Experiment.csv`; return the table and the removed keys.

    MeasureImageQuality aggregates over the images of one task, so a split run's values are wrong.
    """
    if experiment is None:
        return None, []
    removed = experiment["Key"].str.startswith(EXPERIMENT_WIDE_PREFIX)
    return experiment.loc[~removed], experiment.loc[removed, "Key"].tolist()


def main() -> None:
    """Parse arguments, merge the exports and write the merged folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path, help="Per-task folders")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    merged = merge_exports([read_export(folder) for folder in args.exports])
    merged.experiment, removed = drop_experiment_wide_values(merged.experiment)
    report = validate_joins(merged)
    write_export(merged, args.output)
    summary = {
        **asdict(report),
        "n_tasks": len(args.exports),
        "removed_experiment_keys": removed,
    }
    (args.output / "merge_report.json").write_text(json.dumps(summary, indent=2))
    if report.errors:
        raise SystemExit("Join validation failed:\n" + "\n".join(report.errors))


if __name__ == "__main__":
    main()
