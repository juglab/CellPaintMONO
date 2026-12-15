"""Summary of agreement and distortion per feature group."""

from __future__ import annotations

from typing import Any

import pandas as pd

DEFAULT_GROUPS: list[dict[str, Any]] = [
    {"name": "Shape, size, neighbours", "families": ["Shape", "Neighbours"]},
    {
        "name": "DNA, ER, RNA intensity and radial distribution",
        "families": ["Intensity", "Radial distrib."],
        "channels": ["DNA", "ER", "RNA"],
    },
    {
        "name": "AGP and Mito intensity",
        "families": ["Intensity"],
        "channels": ["AGP", "Mito"],
    },
    {"name": "Granularity beyond scale 1", "families": ["Granularity"], "min_scale": 2},
    {"name": "Colocalisation", "families": ["Colocalisation"]},
]


def group_mask(table: pd.DataFrame, group: dict[str, Any]) -> pd.Series:
    """Rows of a per-feature table in a group (`families`, optional `channels` and `min_scale`)."""
    mask = table["family"].isin(group["families"])
    if "channels" in group:
        mask &= table["channel"].isin(group["channels"])
    if "min_scale" in group:
        mask &= table["scale"] >= group["min_scale"]
    return mask


def group_summary(
    agreement: pd.DataFrame,
    distortion: pd.DataFrame,
    groups: list[dict[str, Any]],
) -> pd.DataFrame:
    """Per feature group: `min` and `max` over compartments of the per-compartment median, and the overall median.

    Covers `rho`, `ratio_to_noise` and `fraction_of_well`.
    """
    rows = []
    for group in groups:
        row: dict[str, Any] = {"group": group["name"]}
        for table, column in (
            (agreement, "rho"),
            (distortion, "ratio_to_noise"),
            (distortion, "fraction_of_well"),
        ):
            sub = table[group_mask(table, group)]
            per_comp = sub.groupby("compartment")[column].median()
            row[f"{column}_min"] = per_comp.min()
            row[f"{column}_max"] = per_comp.max()
            row[f"{column}_all"] = sub[column].median()
        row["n_features"] = int(group_mask(distortion, group).sum())
        rows.append(row)
    return pd.DataFrame(rows)
