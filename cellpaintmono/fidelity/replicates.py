"""Replicate wells against all other wells, per feature.

A replicate set is the wells that share a perturbation within one group (cell
line, plate, ...). For each feature, every replicate well is compared with the
pooled values of all other wells of its group ("rest"), in the reference and in
the test run. Distances are Wasserstein-1 in units of the reference spread of the
group, so original and test values are on the same scale.

If replicates are closer to each other than to the rest, the perturbation has a
visible effect on that feature; the `separation` ratio (W1 to rest / W1 between
replicates) asks whether the test run keeps that effect.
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
    """Whether an `Image.csv` column is an image-level measurement.

    Parameters
    ----------
    name : str
        Column name, already accepted by `features.is_feature`.

    Returns
    -------
    bool
        False for timing, error and image geometry bookkeeping.
    """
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
    """Group, replicate set and control flag of each well of a run.

    Parameters
    ----------
    image : pandas.DataFrame
        `Image.csv` with a `well_id` column.
    well_keys : list of str
        `Image.csv` columns joined into `well_id`.
    replicate_column : str
        Column naming the perturbation; wells sharing it within a group are
        replicates.
    group_column : str or list of str or None
        Column(s) of the group; with several columns a group is one combination
        of their values, labelled by the values joined with spaces. One group
        for all wells if None.
    control_column : str or None
        Boolean column marking control wells; ignored if absent.
    metadata : str or pathlib.Path or None
        CSV with one row per well (e.g. built from the plate maps). The columns
        are read from `Image.csv` if None.
    metadata_keys : dict of str to str or None
        `Image.csv` well key to the matching CSV column. Keys absent from the
        dict are expected under the same name in the CSV.

    Returns
    -------
    pandas.DataFrame
        One row per well of the run with metadata: `well_id`, `group`,
        `replicate_set`, `control`.

    Raises
    ------
    ValueError
        If a required column is missing.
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
    """Replicate sets to analyse.

    Parameters
    ----------
    wells : pandas.DataFrame
        Output of `well_table`.
    names : list of str or None
        Perturbations to analyse in every group where they have enough wells.
        If None, a random choice of non-control sets.
    max_sets : int or None
        Largest number of sets drawn when `names` is None; all if None.
    min_replicates : int
        Fewest wells for a set to be analysed.
    rng : numpy.random.Generator
        Random generator for the choice.

    Returns
    -------
    pandas.DataFrame
        One row per set: `group`, `replicate_set`, `n_wells`, `wells`
        (`;`-separated well ids).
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
    """W1 of each replicate to the rest, and between replicate pairs.

    Parameters
    ----------
    values : numpy.ndarray
        Feature values of all objects (or images) of the group in one series.
    well_ids : numpy.ndarray
        Well id of each value.
    replicate_wells : list of str
        Wells of the replicate set.
    rest_wells : list of str
        All other wells of the group.
    scale : float
        Reference spread of the feature in the group; distances are divided by it.

    Returns
    -------
    pandas.DataFrame
        Rows `kind` = "to_rest" (one per replicate well, `well_id`) and
        "between_replicates" (one per pair, `well_id` = "a|b"), with `w1` and
        `n_values` (values of the replicate well, or of both wells).
    """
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
    """Reference spread used as the distance unit, NaN if zero.

    Parameters
    ----------
    values : numpy.ndarray
        Reference values of the group.

    Returns
    -------
    float
        1.4826 * MAD, or the standard deviation if the MAD is zero (counts and
        other discrete features), or NaN if both are zero.
    """
    spread = robust_spread(values)
    if not spread > 0:
        spread = float(np.nanstd(values))
    return spread if spread > 0 else np.nan


def summarise(distances: pd.DataFrame) -> pd.DataFrame:
    """Median distances per set, feature and series.

    Parameters
    ----------
    distances : pandas.DataFrame
        `replicate_distances` table.

    Returns
    -------
    pandas.DataFrame
        Per `group`, `replicate_set`, `compartment`, `feature`, `series`:
        `to_rest` and `between_replicates` (medians) and `separation` =
        to_rest / between_replicates. Separation above 1: replicates resemble
        each other more than the rest of the group.
    """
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
