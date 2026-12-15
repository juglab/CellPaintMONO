"""Replicate wells against the pooled other wells of their group, per feature.

W1 in units of the group's reference spread; `separation` = W1 to rest / W1 between replicates.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from .distances import w1
from .features import robust_spread
from .io import WELL_ID, make_id, read_cellprofiler_csv

GROUP = "group"
REPLICATE_SET = "replicate_set"
CONTROL = "control"
IMAGE_COMPARTMENT = "Image"
IMAGE_NON_FEATURE_PREFIXES = (
    "ExecutionTime",
    "ModuleError",
    "ProcessingStatus",
    "Group_",
    "Height_",
    "Width_",
    "Scaling_",
    "MD5Digest",
    "URL_",
)


def is_image_feature(name: str) -> bool:
    """Whether an `Image.csv` column is an image-level measurement (not timing, errors or geometry)."""
    return not name.startswith(IMAGE_NON_FEATURE_PREFIXES)


def _as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _as_list(columns: str | list[str] | None) -> list[str]:
    if columns is None:
        return []
    return [columns] if isinstance(columns, str) else list(columns)


def well_table(
    image: pd.DataFrame,
    well_keys: list[str],
    replicate_column: str,
    group_column: str | list[str] | None = None,
    control_column: str | None = None,
    metadata: str | Path | None = None,
    metadata_keys: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Columns `well_id`, `group`, `replicate_set` and `control` for each well of the run.

    Metadata comes from `metadata` (one row per well; `metadata_keys` maps `Image.csv` well keys
    to its columns) or from `Image.csv` if None. Several group columns form one group per combination.
    """
    wells = image[[WELL_ID]].drop_duplicates()
    if metadata is None:
        source, id_columns = image, None
    else:
        metadata_keys = metadata_keys or {}
        source = read_cellprofiler_csv(metadata)
        id_columns = [metadata_keys.get(k, k) for k in well_keys]
        missing = [c for c in id_columns if c not in source]
        if missing:
            raise ValueError(f"Columns {missing} not in {metadata}")
        source = source.assign(**{WELL_ID: make_id(source, id_columns)})
    group_columns = _as_list(group_column)
    for column in (replicate_column, *group_columns):
        if column not in source:
            raise ValueError(f"Replicate metadata has no column {column!r}")
    group = (
        source[group_columns].astype(str).agg(" ".join, axis=1)
        if group_columns
        else "all"
    )
    out = pd.DataFrame(
        {
            WELL_ID: source[WELL_ID],
            GROUP: group,
            REPLICATE_SET: source[replicate_column].astype(str),
            CONTROL: (
                _as_bool(source[control_column])
                if control_column and control_column in source
                else False
            ),
        }
    ).drop_duplicates(WELL_ID)
    return wells.merge(out, on=WELL_ID, how="inner").reset_index(drop=True)


def choose_sets(
    wells: pd.DataFrame,
    names: list[str] | None,
    max_sets: int | None,
    min_replicates: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Replicate sets with at least `min_replicates` wells: `group`, `replicate_set`, `n_wells`, `wells` (`;`-separated).

    The perturbations in `names`, or up to `max_sets` random non-control sets if None.
    """
    sets = (
        wells.groupby([GROUP, REPLICATE_SET], sort=True)
        .agg(
            n_wells=(WELL_ID, "size"),
            control=(CONTROL, "any"),
            wells=(WELL_ID, ";".join),
        )
        .reset_index()
    )
    sets = sets[sets["n_wells"] >= min_replicates]
    if names is not None:
        sets = sets[sets[REPLICATE_SET].isin([str(n) for n in names])]
    else:
        sets = sets[~sets["control"]]
        if max_sets is not None and len(sets) > max_sets:
            sets = sets.iloc[np.sort(rng.choice(len(sets), max_sets, replace=False))]
    return sets.drop(columns="control").reset_index(drop=True)


def set_distances(
    values: npt.NDArray,
    well_ids: npt.NDArray,
    replicate_wells: list[str],
    rest_wells: list[str],
    scale: float,
) -> pd.DataFrame:
    """W1 / `scale` of each replicate well to the rest ("to_rest") and between replicate pairs ("between_replicates")."""
    rest = values[np.isin(well_ids, rest_wells)]
    by_well = {w: values[well_ids == w] for w in replicate_wells}
    rows = []
    for w, v in by_well.items():
        n = int((~np.isnan(v)).sum())
        rows.append(("to_rest", w, w1(v, rest) / scale, n))
    for a, b in combinations(replicate_wells, 2):
        n = int((~np.isnan(by_well[a])).sum() + (~np.isnan(by_well[b])).sum())
        rows.append(
            ("between_replicates", f"{a}|{b}", w1(by_well[a], by_well[b]) / scale, n)
        )
    return pd.DataFrame(rows, columns=["kind", WELL_ID, "w1", "n_values"])


def group_scale(values: npt.NDArray) -> float:
    """1.4826 * MAD of the group's reference values, the SD if the MAD is zero, NaN if both are zero."""
    spread = robust_spread(values)
    if not spread > 0:
        spread = float(np.nanstd(values))
    return spread if spread > 0 else np.nan


def summarise(distances: pd.DataFrame) -> pd.DataFrame:
    """Median `to_rest` and `between_replicates` per set, feature and series, and `separation` = their ratio."""
    keys = [GROUP, REPLICATE_SET, "compartment", "feature", "series"]
    out = (
        distances.groupby([*keys, "kind"], sort=False)["w1"]
        .median()
        .unstack("kind")
        .reindex(columns=["to_rest", "between_replicates"])
        .reset_index()
    )
    out.columns.name = None
    out["separation"] = out["to_rest"] / out["between_replicates"]
    return out
