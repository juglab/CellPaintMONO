"""MicroSplit posterior samples against the mmse prediction and the original.

Follows each original cell into the mmse and sample runs through the saved nucleus pairs
and summarises error, uncertainty (sample spread) and calibration per feature, in robust z.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from scipy.stats import rankdata

from .features import annotate_features, filter_for_distances, is_feature
from .io import IMAGE_ID, TEXT_PREFIXES, make_id

PRIMARY = "Nuclei"
PARENT = "Parent_Nuclei"
IMAGE_KEYS = ["Metadata_Plate", "Metadata_Well", "Metadata_Site"]


def read_images(folder: str | Path) -> pd.DataFrame:
    """`ImageNumber` and `image_id` (plate_well_site) of a fidelity input folder's `Image.csv`."""
    image = pd.read_csv(
        Path(folder) / "Image.csv", usecols=["ImageNumber", *IMAGE_KEYS], dtype=str
    )
    image["ImageNumber"] = image["ImageNumber"].astype(int)
    image[IMAGE_ID] = make_id(image, IMAGE_KEYS)
    return image[["ImageNumber", IMAGE_ID]]


def read_objects(
    path: str | Path, image_numbers: set[int], block_mb: int = 64
) -> pd.DataFrame:
    """Rows of a large CellProfiler object table for some images only, streamed block by block.

    Numeric columns are float32; `ImageNumber`, `ObjectNumber` and the parent column are int.
    """
    header = pd.read_csv(path, nrows=0).columns
    types = {
        c: pa.string()
        if c.startswith(TEXT_PREFIXES) or c.startswith("Metadata")
        else pa.float64()
        for c in header
    }
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=block_mb << 20),
        convert_options=pacsv.ConvertOptions(column_types=types),
    )
    wanted = pa.array(sorted(float(i) for i in image_numbers))
    keep = []
    for batch in reader:
        mask = pc.is_in(batch.column("ImageNumber"), value_set=wanted)
        if pc.any(mask).as_py():
            keep.append(batch.filter(mask))
    numeric = [c for c in header if types[c] == pa.float64()]
    if not keep:
        return pd.DataFrame(columns=list(header))
    table = pa.Table.from_batches(keep).select(numeric)
    df = pd.DataFrame(
        {c: table.column(c).to_numpy(zero_copy_only=False) for c in numeric}
    )
    for c in df.columns:
        if c in ("ImageNumber", "ObjectNumber", PARENT):
            df[c] = df[c].fillna(0).astype(int)
        else:
            df[c] = df[c].astype(np.float32)
    return df


@dataclass
class LinkedCells:
    """Robust z-scores of the same original cells in every run; `samples` has shape (K, cells, features)."""

    compartment: str
    features: pd.DataFrame
    cells: pd.DataFrame
    original: npt.NDArray
    mmse: npt.NDArray
    samples: npt.NDArray


def linked_nuclei(pair_files: dict[str, str | Path]) -> pd.DataFrame:
    """Original nuclei matched in every run (`pair_files`: run name to its `object_pairs.csv`), one column per run."""
    linked = None
    for run, path in pair_files.items():
        pairs = pd.read_csv(path)
        pairs = pairs[pairs["compartment"] == PRIMARY]
        pairs = pairs[[IMAGE_ID, "ref_object", "test_object"]].rename(
            columns={"test_object": run}
        )
        linked = pairs if linked is None else linked.merge(pairs, on=[IMAGE_ID, "ref_object"])
    return linked.reset_index(drop=True)


def child_numbers(
    table: pd.DataFrame, images: pd.DataFrame, compartment: str
) -> pd.Series:
    """Row position in `table` of each nucleus's object, indexed by (image_id, nucleus number)."""
    image_id = table["ImageNumber"].map(images.set_index("ImageNumber")[IMAGE_ID])
    parent = table["ObjectNumber"] if compartment == PRIMARY else table[PARENT]
    index = pd.MultiIndex.from_arrays([image_id, parent])
    rows = pd.Series(np.arange(len(table)), index=index)
    return rows[~rows.index.duplicated(keep="first")]


def link_compartment(
    compartment: str,
    nuclei: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    images: dict[str, pd.DataFrame],
    sample_runs: list[str],
    clip: float = 10.0,
    max_missing: float = 0.05,
    exclude_images: tuple[str, ...] = ("RescaleIntensity",),
    channels: list[str] | None = None,
) -> LinkedCells:
    """Linked, robust z-scored feature values of one compartment.

    `tables` and `images` map run names (`original`, `mmse` and the sample runs) to their tables;
    z-scores are clipped to [-clip, clip].
    """
    runs = ["original", "mmse", *sample_runs]
    rows = {}
    for run in runs:
        lookup = child_numbers(tables[run], images[run], compartment)
        number = nuclei["ref_object"] if run == "original" else nuclei[run]
        rows[run] = lookup.reindex(pd.MultiIndex.from_arrays([nuclei[IMAGE_ID], number]))
    ok = np.logical_and.reduce([r.notna().to_numpy() for r in rows.values()])
    cells = nuclei.loc[ok, [IMAGE_ID, "ref_object"]].reset_index(drop=True)
    picked = {
        run: tables[run].iloc[rows[run].to_numpy()[ok].astype(int)].reset_index(drop=True)
        for run in runs
    }
    names = [
        c
        for c in tables["original"].columns
        if is_feature(c, list(exclude_images))
        and all(c in tables[r].columns for r in runs)
    ]
    names = filter_for_distances(tables["original"], names, max_missing)
    reference = tables["original"][names].to_numpy(dtype=np.float64)
    median = np.nanmedian(reference, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(reference - median), axis=0)

    def scale(run: str) -> npt.NDArray:
        values = picked[run][names].to_numpy(dtype=np.float64)
        return np.clip((values - median) / spread, -clip, clip).astype(np.float32)

    if channels is None:
        prefix = "Intensity_MeanIntensity_"
        channels = [
            c[len(prefix):]
            for c in names
            if c.startswith(prefix) and c[len(prefix):] not in exclude_images
        ]
    return LinkedCells(
        compartment=compartment,
        features=annotate_features(names, channels),
        cells=cells,
        original=scale("original"),
        mmse=scale("mmse"),
        samples=np.stack([scale(r) for r in sample_runs]),
    )


def _ranks(x: npt.NDArray) -> npt.NDArray:
    """Average ranks of each column, NaN kept."""
    return rankdata(x, axis=0, nan_policy="omit")


def _pearson_columns(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """Pearson correlation per column over rows where both are not NaN; NaN if fewer than 3."""
    ok = ~(np.isnan(a) | np.isnan(b))
    n = ok.sum(axis=0)
    a = np.where(ok, a, 0.0)
    b = np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a.sum(0) / n, b.sum(0) / n
        da, db = np.where(ok, a - ma, 0.0), np.where(ok, b - mb, 0.0)
        r = (da * db).sum(0) / np.sqrt((da**2).sum(0) * (db**2).sum(0))
    r[n < 3] = np.nan
    return r


def _spearman_columns(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """Spearman correlation per column; both arrays must have NaN in the same places."""
    return _pearson_columns(_ranks(a), _ranks(b))


def _sd(x: npt.NDArray, axis: int = 0) -> npt.NDArray:
    return np.nanstd(x, axis=axis, ddof=1)


def feature_metrics(linked: LinkedCells) -> pd.DataFrame:
    """Error, uncertainty and calibration of every feature (see `_feature_metrics`)."""
    with warnings.catch_warnings():
        # features missing in some cells give empty slices; they stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return _feature_metrics(linked)


def _feature_metrics(linked: LinkedCells) -> pd.DataFrame:
    """Error, uncertainty and calibration of every feature, in robust z.

    Columns: `rho_*` per-cell Spearman rho with the original; `rmse_*` and `bias_*` against the
    original; `spread` RMS sample SD; `spread_skill` spread * sqrt((K + 1) / K) / rmse_sample_mean
    (1 = calibrated); `spread_error_rho`; `coverage` fraction of originals inside the sample range;
    `rank_0..rank_K` rank histogram; `sd_ratio_*` prediction SD / original SD;
    `mmse_minus_sample_mean`, `averaging_gap`; `*_offset_removed` after subtracting each image's
    median shift; `offset_share` fraction of the squared error that is such a shift.
    """
    o, m, s = linked.original, linked.mmse, linked.samples
    k = s.shape[0]
    valid = ~(np.isnan(o) | np.isnan(m) | np.isnan(s).any(axis=0))
    o = np.where(valid, o, np.nan)
    m = np.where(valid, m, np.nan)
    s = np.where(valid[None], s, np.nan)
    s_mean = np.nanmean(s, axis=0)
    cell_spread = _sd(s, axis=0)
    err_mean = s_mean - o

    out = linked.features.copy()
    out.insert(0, "compartment", linked.compartment)
    out["n_cells"] = valid.sum(axis=0)
    r_o, r_m = _ranks(o), _ranks(m)
    r_s = [_ranks(s[i]) for i in range(k)]
    out["rho_mmse"] = _pearson_columns(r_o, r_m)
    out["rho_sample"] = np.nanmean([_pearson_columns(r_o, r) for r in r_s], axis=0)
    out["rho_sample_mean"] = _spearman_columns(o, s_mean)
    out["rho_between_samples"] = np.nanmean(
        [_pearson_columns(r_s[i], r_s[j]) for i in range(k) for j in range(i + 1, k)], axis=0
    )
    out["rho_mmse_sample"] = np.nanmean([_pearson_columns(r_m, r) for r in r_s], axis=0)
    out["rmse_mmse"] = np.sqrt(np.nanmean((m - o) ** 2, axis=0))
    out["rmse_sample"] = np.sqrt(np.nanmean((s - o[None]) ** 2, axis=(0, 1)))
    out["rmse_sample_mean"] = np.sqrt(np.nanmean(err_mean**2, axis=0))
    out["bias_mmse"] = np.nanmean(m - o, axis=0)
    out["bias_sample"] = np.nanmean(s - o[None], axis=(0, 1))
    out["spread"] = np.sqrt(np.nanmean(cell_spread**2, axis=0))
    out["spread_skill"] = out["spread"] * np.sqrt((k + 1) / k) / out["rmse_sample_mean"]
    err_abs = np.where(np.isnan(cell_spread), np.nan, np.abs(err_mean))
    out["spread_error_rho"] = _spearman_columns(cell_spread, err_abs)
    below = (s < o[None]).sum(axis=0).astype(float)
    ties = (s == o[None]).sum(axis=0)
    # ties (e.g. counts) split evenly: rank = below + half the ties, rounded down
    rank = np.where(valid, np.floor(below + ties / 2), np.nan)
    n = valid.sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        for r in range(k + 1):
            out[f"rank_{r}"] = (rank == r).sum(axis=0) / n
        inside = valid & (o >= np.nanmin(s, axis=0)) & (o <= np.nanmax(s, axis=0))
        out["coverage"] = inside.sum(axis=0) / n
        sd_o = _sd(o)
        out["sd_ratio_mmse"] = _sd(m) / sd_o
        out["sd_ratio_sample"] = np.nanmean([_sd(s[i]) for i in range(k)], axis=0) / sd_o
        out["mmse_minus_sample_mean"] = np.nanmean(m - s_mean, axis=0)
        out["averaging_gap"] = np.sqrt(np.nanmean((m - s_mean) ** 2, axis=0)) / out["spread"]

        # the same after removing each image's shared shift, as per-plate normalisation would
        shift = (
            pd.DataFrame(err_mean)
            .groupby(linked.cells[IMAGE_ID].to_numpy())
            .transform("median")
            .to_numpy()
        )
        s_off = s - shift[None]
        m_off = m - shift
        err_off = s_mean - shift - o
        rmse_off = np.sqrt(np.nanmean(err_off**2, axis=0))
        out["rmse_mmse_offset_removed"] = np.sqrt(np.nanmean((m_off - o) ** 2, axis=0))
        out["spread_skill_offset_removed"] = out["spread"] * np.sqrt((k + 1) / k) / rmse_off
        inside = valid & (o >= np.nanmin(s_off, axis=0)) & (o <= np.nanmax(s_off, axis=0))
        out["coverage_offset_removed"] = inside.sum(axis=0) / n
        out["offset_share"] = 1 - rmse_off**2 / out["rmse_sample_mean"].to_numpy() ** 2
    return out


def reliability(linked: LinkedCells, n_bins: int = 10) -> pd.DataFrame:
    """Per feature, cells in `n_bins` equal bins of spread: RMS spread, scaled sample-mean error and mmse error."""
    o, m, s = linked.original, linked.mmse, linked.samples
    k = s.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cell_spread = _sd(s, axis=0)
        err = np.nanmean(s, axis=0) - o
    rows = []
    for j, name in enumerate(linked.features["feature"]):
        sp, e, em = cell_spread[:, j], err[:, j], m[:, j] - o[:, j]
        ok = ~(np.isnan(sp) | np.isnan(e) | np.isnan(em))
        if ok.sum() < n_bins * 5:
            continue
        sp, e, em = sp[ok], e[ok], em[ok]
        order = np.argsort(sp, kind="stable")
        for b, idx in enumerate(np.array_split(order, n_bins)):
            rows.append(
                {
                    "compartment": linked.compartment,
                    "feature": name,
                    "bin": b,
                    "spread": float(np.sqrt(np.mean(sp[idx] ** 2))),
                    "error": float(np.sqrt(np.mean(e[idx] ** 2) * k / (k + 1))),
                    "error_mmse": float(np.sqrt(np.mean(em[idx] ** 2))),
                }
            )
    return pd.DataFrame(rows)


def measurement_name(feature: str, channels: str | float | None) -> str:
    """Feature name with its channels replaced by `{ch}` (or `{ch1}`, `{ch2}`), e.g. `Correlation_K_{ch1}_{ch2}`."""
    if not isinstance(channels, str) or not channels:
        return feature
    found = channels.split("-")
    tokens = ["{ch}"] if len(found) == 1 else [f"{{ch{i + 1}}}" for i in range(len(found))]
    padded = f"_{feature}_"
    for ch, token in zip(found, tokens, strict=True):
        padded = padded.replace(f"_{ch}_", f"_{token}_", 1)
    return padded[1:-1]


RANK_VALUES = {
    "error_mmse": "rmse_mmse",
    "error_sample": "rmse_sample",
    "rho_mmse": "rho_mmse",
    "rho_sample": "rho_sample",
    "uncertainty": "spread",
    "rho_between_samples": "rho_between_samples",
    "uncertainty_vs_error": "spread_skill",
    "inside_sample_range": "coverage",
    "inside_sample_range_shift_removed": "coverage_offset_removed",
    "spread_error_rho": "spread_error_rho",
    "variation_kept_mmse": "sd_ratio_mmse",
    "variation_kept_sample": "sd_ratio_sample",
}


def feature_ranking(
    metrics: pd.DataFrame, level: str = "measurement", min_experiments: int = 1
) -> pd.DataFrame:
    """Rank features from best to worst reproduced, with uncertainty.

    Values are medians over each experiment's groups, then over experiments. `difference_index`
    (0-100) averages the percentile ranks of error and 1 - rho; `uncertainty_index` is the
    percentile rank of the spread. `level="measurement"` pools channels via `measurement_name`.
    """
    d = metrics.copy()
    if level == "measurement":
        d["name"] = [measurement_name(f, c) for f, c in zip(d["feature"], d["channels"], strict=True)]
    elif level == "feature":
        d["name"] = d["feature"]
    else:
        raise ValueError(f"level must be 'measurement' or 'feature', not {level!r}")
    cols = list(RANK_VALUES.values())
    keys = ["compartment", "name", "family"]
    per_exp = d.groupby(["experiment", *keys], dropna=False)[cols].median().reset_index()
    out = per_exp.groupby(keys, dropna=False)[cols].median()
    out["n_experiments"] = per_exp.groupby(keys, dropna=False)["experiment"].nunique()
    out["experiments"] = per_exp.groupby(keys, dropna=False)["experiment"].agg(
        lambda x: " ".join(sorted(set(x)))
    )
    out = out.rename(columns={v: k for k, v in RANK_VALUES.items()}).reset_index()
    out = out[out["n_experiments"] >= min_experiments].reset_index(drop=True)
    error = (out["error_mmse"] + out["error_sample"]) / 2
    disagreement = 1 - (out["rho_mmse"] + out["rho_sample"]) / 2
    out["difference_index"] = 50 * (error.rank(pct=True) + disagreement.rank(pct=True))
    out["uncertainty_index"] = 100 * out["uncertainty"].rank(pct=True)
    out = out.dropna(subset=["difference_index", "uncertainty_index"])
    out = out.rename(columns={"name": "measurement" if level == "measurement" else "feature"})
    first = [out.columns[1], "compartment", "family", "difference_index", "uncertainty_index",
             "n_experiments", "experiments"]
    out = out[first + [c for c in out.columns if c not in first]]
    return out.sort_values("difference_index").reset_index(drop=True)
