"""Figures for the posterior comparison (`cellpaintmono.fidelity.posterior`).

Colours: original = grey, mmse = blue, posterior samples = orange, average of
the samples = purple. All values are in units of the original cell-to-cell
spread (robust z) unless a panel says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from .plotting import STYLE

ORIGINAL = "#8C8C8C"
MMSE = "#2F6FDB"
SAMPLE = "#E8833A"
SAMPLE_MEAN = "#7B4FBF"
FAMILY_LABEL = {"Mean": "Sub-object means", "ObjectSkeleton": "Skeleton"}
FAMILIES = [
    "Shape",
    "Zernike shape",
    "Neighbours",
    "Intensity",
    "Radial distrib.",
    "Granularity",
    "Texture",
    "Colocalisation",
    "ObjectSkeleton",
    "Mean",
]
FAMILY_COLOR = dict(
    zip(
        FAMILIES,
        ["#4C72B0", "#8FAADC", "#64B5CD", "#C44E52", "#DD8452", "#55A868",
         "#8172B3", "#937860", "#DA8BC3", "#BBBBBB"],
        strict=True,
    )
)


# first central moments are zero by definition (their values are rounding noise);
# sub-object positions and object numbers are bookkeeping, not measurements
DEGENERATE = ("CentralMoment_0_1", "CentralMoment_1_0", "_Location_", "_Number_Object_Number")


def drop_degenerate(table: pd.DataFrame) -> pd.DataFrame:
    """Rows of a per-feature table without features that carry no signal."""
    bad = table["feature"].str.contains("|".join(DEGENERATE))
    return table[~bad].reset_index(drop=True)


def load_groups(root: str | Path, groups: list[tuple[str, str]] | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`metrics.csv` and `reliability.csv` of several groups, concatenated.

    Parameters
    ----------
    root : str or pathlib.Path
        Output root of `posterior_uncertainty.py`.
    groups : list of (experiment, group) or None
        Groups to load; every finished group (with DONE) if None.

    Returns
    -------
    tuple of pandas.DataFrame
        Metrics and reliability, without degenerate features.
    """
    root = Path(root)
    if groups is None:
        groups = [(p.parent.parent.name, p.parent.name) for p in sorted(root.glob("*/*/DONE"))]
    m = pd.concat([pd.read_csv(root / e / g / "metrics.csv") for e, g in groups], ignore_index=True)
    r = pd.concat([pd.read_csv(root / e / g / "reliability.csv") for e, g in groups], ignore_index=True)
    return drop_degenerate(m), drop_degenerate(r)


def family_label(name: str) -> str:
    """Display name of a feature family."""
    return FAMILY_LABEL.get(name, name)


def present_families(metrics: pd.DataFrame) -> list[str]:
    """Families of `FAMILIES` that occur in `metrics`, in display order."""
    have = set(metrics["family"])
    return [f for f in FAMILIES if f in have]


def calibrated_coverage(k: int) -> float:
    """Fraction of cells inside the range of k samples when calibrated."""
    return (k - 1) / (k + 1)


def _style() -> None:
    plt.rcParams.update(STYLE)


def _k(metrics: pd.DataFrame) -> int:
    return sum(c.startswith("rank_") for c in metrics.columns) - 1


def plot_cell_examples(
    cells: dict,
    examples: list[tuple[str, str]],
    n_cells: int = 30,
    seed: int = 0,
) -> plt.Figure:
    """Original, mmse and the five samples of the same cells, for a few features.

    Parameters
    ----------
    cells : dict
        Contents of a `cells.npz` written by `posterior_uncertainty.py`.
    examples : list of (compartment, feature)
        Features to show, one panel each.
    n_cells : int
        Random cells per panel, sorted by their original value.
    seed : int
        Seed of the random choice.

    Returns
    -------
    matplotlib.figure.Figure
        One row of panels.
    """
    _style()
    fig, axes = plt.subplots(len(examples), 1, figsize=(7.2, 1.9 * len(examples)), squeeze=False)
    rng = np.random.default_rng(seed)
    for ax, (comp, feature) in zip(axes[:, 0], examples, strict=True):
        names = list(cells[f"{comp}/features"])
        j = names.index(feature)
        o = cells[f"{comp}/original"][:, j].astype(float)
        m = cells[f"{comp}/mmse"][:, j].astype(float)
        s = cells[f"{comp}/samples"][:, :, j].astype(float)
        ok = np.flatnonzero(~(np.isnan(o) | np.isnan(m) | np.isnan(s).any(axis=0)))
        k = s.shape[0]
        inside_all = (o[ok] >= s[:, ok].min(0)) & (o[ok] <= s[:, ok].max(0))
        pick = rng.choice(ok, min(n_cells, len(ok)), replace=False)
        pick = pick[np.argsort(o[pick])]
        x = np.arange(len(pick))
        lo, hi = s[:, pick].min(0), s[:, pick].max(0)
        inside = (o[pick] >= lo) & (o[pick] <= hi)
        ax.vlines(x, lo, hi, color=SAMPLE, lw=4, alpha=0.35, label=f"range of the {k} samples")
        for i in range(k):
            ax.scatter(x, s[i, pick], s=6, color=SAMPLE, zorder=3, label="samples" if i == 0 else None)
        ax.scatter(x, m[pick], s=22, marker="D", facecolor="none", edgecolor=MMSE, lw=1, zorder=4, label="mmse")
        ax.scatter(x[inside], o[pick][inside], s=26, color=ORIGINAL, zorder=5, label="original (inside range)")
        ax.scatter(x[~inside], o[pick][~inside], s=26, color="black", marker="x", zorder=5, label="original (outside range)")
        ax.set_xticks([])
        ax.set_xlabel(f"{len(pick)} random cells, sorted by original value")
        ax.set_ylabel("robust z")
        ax.set_title(
            f"{comp} {feature}: original inside the sample range in "
            f"{inside_all.mean():.0%} of all cells (calibrated: {calibrated_coverage(k):.0%})",
            loc="left",
        )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.tight_layout()
    return fig


def plot_error_vs_uncertainty(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Per feature: uncertainty (x) against error (y); the diagonal = honest.

    The error is that of the average of the K samples, scaled by sqrt(K / (K + 1))
    so that a calibrated posterior lies on the diagonal. Above the diagonal the
    samples agree more than they should (overconfident).

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per compartment.
    """
    _style()
    k = _k(metrics)
    comps = [c for c in ["Nuclei", "Cells", "Cytoplasm"] if c in set(metrics["compartment"])]
    fig, axes = plt.subplots(1, len(comps), figsize=(2.5 * len(comps) + 1.3, 2.9), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    d = metrics.assign(err=metrics["rmse_sample_mean"] * np.sqrt(k / (k + 1)))
    handles = {}
    d = d[(d["spread"] > 0) & (d["err"] > 0)]
    lim = (max(1e-3, d["spread"].quantile(0.001) / 1.5), d["err"].max() * 1.5)
    for ax, comp in zip(axes, comps, strict=True):
        c = d[d["compartment"] == comp]
        for fam in present_families(c):
            f = c[c["family"] == fam]
            handles[fam] = ax.scatter(f["spread"], f["err"], s=5, alpha=0.6, color=FAMILY_COLOR[fam], lw=0)
        ax.plot(lim, lim, color="black", lw=0.8, ls="--")
        over = (c["err"] > c["spread"]).mean()
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"{comp}\n{over:.0%} of features overconfident", loc="left")
        ax.set_xlabel("uncertainty: spread of the samples")
        ax.text(0.04, 0.96, "overconfident\n(error > uncertainty)", transform=ax.transAxes, va="top", fontsize=6, color="#555555")
        ax.text(0.96, 0.04, "cautious", transform=ax.transAxes, ha="right", fontsize=6, color="#555555")
    axes[0].set_ylabel("error of the sample average")
    fams = [f for f in FAMILIES if f in handles]
    axes[-1].legend([handles[f] for f in fams], [family_label(f) for f in fams], frameon=False,
                    loc="upper left", bbox_to_anchor=(1, 1), markerscale=2)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_rank_histograms(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Where the original falls among the K sorted samples, per family.

    Flat bars at 1 / (K + 1) = calibrated; tall outer bars = the samples miss the
    original (overconfident); one tall side = a shift in one direction.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        One small panel per feature family.
    """
    _style()
    k = _k(metrics)
    fams = present_families(metrics)
    cols = min(5, len(fams))
    rows = int(np.ceil(len(fams) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.55 * cols, 1.6 * rows), sharey=True, squeeze=False)
    ranks = [f"rank_{r}" for r in range(k + 1)]
    ymax = metrics.groupby("family")[ranks].mean().to_numpy().max() * 1.1
    for ax, fam in zip(axes.flat, fams, strict=False):
        f = metrics[metrics["family"] == fam]
        h = f[ranks].mean()
        ax.bar(range(k + 1), h, color=FAMILY_COLOR[fam], width=0.8)
        ax.axhline(1 / (k + 1), color="black", ls="--", lw=0.8)
        ax.set_title(f"{family_label(fam)}\ninside range {f['coverage'].mean():.0%}", fontsize=7)
        ax.set_xticks([0, k])
        ax.set_xticklabels(["below\nall", "above\nall"], fontsize=6)
        ax.set_ylim(0, ymax)
    for ax in axes.flat[len(fams):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction of cells")
    fig.suptitle(
        (title + "\n" if title else "")
        + f"Rank of the original among the {k} samples (dashed = calibrated, "
        f"{calibrated_coverage(k):.0%} inside)",
        x=0.01, ha="left", fontsize=8,
    )
    fig.tight_layout()
    return fig


def plot_offset_effect(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """How much of the miss is a shift shared by all cells of an image?

    Per family: how often the original falls inside the sample range, as
    measured and after removing each image's shared shift (what per-plate
    normalisation would do), and the share of the error that is such a shift.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups (with the `*_offset_removed` columns).
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Two panels of bars.
    """
    _style()
    k = _k(metrics)
    fams = present_families(metrics)
    g = metrics.groupby("family")[["coverage", "coverage_offset_removed", "offset_share"]].median().loc[fams]
    y = np.arange(len(fams))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 0.3 * len(fams) + 1.3), sharey=True,
                             gridspec_kw={"wspace": 0.1})
    ax = axes[0]
    ax.barh(y - 0.2, g["coverage"], height=0.38, color=SAMPLE, label="as measured")
    ax.barh(y + 0.2, g["coverage_offset_removed"], height=0.38, color=SAMPLE_MEAN,
            label="image shift removed")
    ax.axvline(calibrated_coverage(k), color="black", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_title(f"original inside sample range (honest {calibrated_coverage(k):.0%})", loc="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2)
    ax.set_yticks(y)
    ax.set_yticklabels([family_label(f) for f in fams])
    ax.invert_yaxis()
    ax = axes[1]
    ax.barh(y, g["offset_share"], height=0.6, color="#999999")
    ax.set_xlim(0, 1)
    ax.set_title("share of the error that is an image shift", loc="left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", y=1.12)
    return fig


def plot_reliability(reliability: pd.DataFrame, metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Does a larger uncertainty mean a larger error? Cells binned by uncertainty.

    Per family the median over features of each uncertainty bin. A rising line
    means the uncertainty points to the wrong cells; on the diagonal it also has
    the right size. Note: the bins are made from the same noisy spread, which
    flattens the line a little (regression to the mean).

    Parameters
    ----------
    reliability : pandas.DataFrame
        `reliability.csv` of one or more groups.
    metrics : pandas.DataFrame
        Matching `metrics.csv` (for the family of each feature).
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Left: sample average; right: mmse.
    """
    _style()
    fam = metrics[["compartment", "feature", "family"]].drop_duplicates()
    d = reliability.merge(fam, on=["compartment", "feature"])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharex=True, sharey=True)
    for ax, col, name in zip(axes, ["error", "error_mmse"], ["sample average", "mmse"], strict=True):
        for f in present_families(d):
            g = d[d["family"] == f].groupby("bin")[["spread", col]].median()
            ax.plot(g["spread"], g[col], "-o", ms=2.5, color=FAMILY_COLOR[f], label=family_label(f), lw=1)
        top = d.groupby(["family", "bin"])[["spread", "error", "error_mmse"]].median().max().max() * 1.05
        ax.plot([0, top], [0, top], color="black", ls="--", lw=0.8)
        ax.set_xlabel("uncertainty of the cells in the bin")
        ax.set_title(f"error of the {name}", loc="left")
    axes[0].set_ylabel("error (RMS, robust z)")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_mmse_vs_samples(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """mmse, one sample and the average of the samples, per feature family.

    Left: per-cell agreement with the original (Spearman rho, higher = better).
    Middle: error (RMS, lower = better). Right: cell-to-cell variation kept,
    prediction SD / original SD (1 = same variation; below 1 = too uniform).

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Three panels of grouped bars.
    """
    _style()
    fams = present_families(metrics)
    g = metrics.groupby("family").median(numeric_only=True).loc[fams]
    panels = [
        ("per-cell agreement (rho)", ["rho_mmse", "rho_sample", "rho_sample_mean"]),
        ("error (RMS, robust z)", ["rmse_mmse", "rmse_sample", "rmse_sample_mean"]),
        ("variation kept (SD ratio)", ["sd_ratio_mmse", "sd_ratio_sample", None]),
    ]
    labels = ["mmse", "one sample", "average of the samples"]
    colors = [MMSE, SAMPLE, SAMPLE_MEAN]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 0.32 * len(fams) + 1.3), sharey=True,
                             gridspec_kw={"wspace": 0.15})
    y = np.arange(len(fams))
    for ax, (name, cols) in zip(axes, panels, strict=True):
        for i, (col, lab, colr) in enumerate(zip(cols, labels, colors, strict=True)):
            if col is None:
                continue
            ax.barh(y + (i - 1) * 0.27, g[col], height=0.26, color=colr, label=lab)
        ax.set_title(name, loc="left")
        if "SD" in name:
            ax.axvline(1, color="black", ls="--", lw=0.8)
            ax.set_xlim(max(0, g[cols[:2]].min().min() - 0.1), max(1.05, g[cols[:2]].max().max() + 0.05))
        if "rho" in name:
            ax.set_xlim(max(0, g[cols].min().min() - 0.1), 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([family_label(f) for f in fams])
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
    if title:
        fig.suptitle(title, x=0.01, ha="left", y=1.1)
    return fig


def plot_agreement_between_samples(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Per feature: how well two samples agree (x) against how well a sample agrees
    with the original (y).

    Per-cell Spearman rho. On the diagonal the samples differ from each other as
    much as from the original (honest uncertainty). Below it the samples agree
    with each other more than with the original: MicroSplit is sure, and wrong.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per compartment.
    """
    _style()
    comps = [c for c in ["Nuclei", "Cells", "Cytoplasm"] if c in set(metrics["compartment"])]
    fig, axes = plt.subplots(1, len(comps), figsize=(2.5 * len(comps) + 1.3, 2.9), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    d = metrics.dropna(subset=["rho_between_samples", "rho_sample"])
    lo = max(-0.1, min(d["rho_between_samples"].quantile(0.005), d["rho_sample"].quantile(0.005)) - 0.05)
    handles = {}
    for ax, comp in zip(axes, comps, strict=True):
        c = d[d["compartment"] == comp]
        for fam in present_families(c):
            f = c[c["family"] == fam]
            handles[fam] = ax.scatter(f["rho_between_samples"], f["rho_sample"], s=5, alpha=0.6,
                                      color=FAMILY_COLOR[fam], lw=0)
        ax.plot([lo, 1], [lo, 1], color="black", ls="--", lw=0.8)
        gap = (c["rho_between_samples"] - c["rho_sample"]).median()
        ax.set_xlim(lo, 1.01)
        ax.set_ylim(lo, 1.01)
        ax.set_title(f"{comp}\nmedian gap {gap:.2f}", loc="left")
        ax.set_xlabel("rho between two samples")
        ax.text(0.96, 0.04, "samples agree,\noriginal differs", transform=ax.transAxes, ha="right",
                fontsize=6, color="#555555")
    axes[0].set_ylabel("rho between sample and original")
    fams = [f for f in FAMILIES if f in handles]
    axes[-1].legend([handles[f] for f in fams], [family_label(f) for f in fams], frameon=False,
                    loc="upper left", bbox_to_anchor=(1, 1), markerscale=2)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def load_distortion(fidelity_root: str | Path, experiment: str, group: str,
                    runs: list[str]) -> pd.DataFrame:
    """Per-image distortion of every feature in each run (fidelity tables).

    Parameters
    ----------
    fidelity_root : str or pathlib.Path
        Folder with one subfolder per run (`/project/.../fidelity/dataset`).
    experiment, group : str
        The group.
    runs : list of str
        Run names.

    Returns
    -------
    pandas.DataFrame
        `distortion_per_feature.csv` of every run with a `run` column.
    """
    parts = []
    for run in runs:
        t = pd.read_csv(Path(fidelity_root) / run / experiment / group / "tables" / "distortion_per_feature.csv")
        parts.append(t.assign(run=run))
    return pd.concat(parts, ignore_index=True)


def plot_distortion_mmse_vs_samples(distortion: pd.DataFrame, title: str = "") -> plt.Figure:
    """Per feature: per-image distortion of mmse (x) against the samples (y).

    Distortion = distance between the predicted and the original cell population
    of an image divided by the noise floor (1 = indistinguishable), from
    `distortion_per_feature.csv` of the fidelity runs. Below the diagonal the
    samples are closer to the original than mmse. Dots: median over the samples,
    lines: their range.

    Parameters
    ----------
    distortion : pandas.DataFrame
        `load_distortion` output (runs `mmse` and samples).
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Left: every feature; right: median per family, mmse vs samples.
    """
    _style()
    keys = [c for c in ["experiment", "group", "compartment", "feature", "family"] if c in distortion]
    distortion = drop_degenerate(distortion)
    col = "ratio_to_noise"
    m = distortion[distortion["run"] == "mmse"].set_index(keys)[col]
    s = distortion[distortion["run"] != "mmse"].groupby(keys)[col]
    d = pd.DataFrame({"mmse": m, "med": s.median(), "lo": s.min(), "hi": s.max()}).dropna()
    d = d[(d > 0).all(axis=1)].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    lim = (min(d["mmse"].min(), d["lo"].min()) / 1.1, max(d["mmse"].max(), d["hi"].max()) * 1.1)
    for fam in present_families(d):
        f = d[d["family"] == fam]
        ax.vlines(f["mmse"], f["lo"], f["hi"], color=FAMILY_COLOR[fam], lw=0.4, alpha=0.4)
        ax.scatter(f["mmse"], f["med"], s=5, color=FAMILY_COLOR[fam], lw=0)
    ax.plot(lim, lim, color="black", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    better = (d["med"] < d["mmse"]).mean()
    ax.set_xlabel("mmse: distance / noise floor")
    ax.set_ylabel("samples: distance / noise floor")
    ax.set_title(f"per feature: samples closer for {better:.0%}", loc="left")
    fams = present_families(d)
    g = d.groupby("family")[["mmse", "med", "lo", "hi"]].median().loc[fams]
    y = np.arange(len(fams))
    ax = axes[1]
    ax.barh(y - 0.2, g["mmse"], height=0.38, color=MMSE, label="mmse")
    ax.barh(y + 0.2, g["med"], height=0.38, color=SAMPLE, label="samples (median)")
    ax.axvline(1, color="black", ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([family_label(f) for f in fams])
    ax.invert_yaxis()
    ax.set_xlabel("distance / noise floor (median over features)")
    ax.set_title("per family (1 = indistinguishable)", loc="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_channel_heatmaps(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Per channel and family: error of mmse, uncertainty, and inside-range rate.

    Only single-channel families (intensity, radial distribution, granularity,
    texture). Medians over features and compartments.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Three heatmaps.
    """
    _style()
    d = metrics.dropna(subset=["channel"])
    fams = [f for f in ["Intensity", "Radial distrib.", "Granularity", "Texture"] if f in set(d["family"])]
    chans = list(dict.fromkeys(d["channel"]))
    k = _k(metrics)
    panels = [
        ("error of mmse (RMS)", "rmse_mmse", "Reds", None),
        ("uncertainty (spread)", "spread", "Oranges", None),
        (f"original inside sample range\n(calibrated {calibrated_coverage(k):.0%})", "coverage", "RdBu",
         TwoSlopeNorm(calibrated_coverage(k), 0, 1)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.35 * len(fams) + 1.4))
    for ax, (name, col, cmap, norm) in zip(axes, panels, strict=True):
        t = d.pivot_table(index="family", columns="channel", values=col, aggfunc="median").reindex(index=fams, columns=chans)
        im = ax.imshow(t.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(t.to_numpy()):
            if np.isfinite(v):
                txt = f"{v:.0%}" if col == "coverage" else f"{v:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(chans)))
        ax.set_xticklabels(chans, rotation=45, ha="right")
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([family_label(f) for f in fams] if ax is axes[0] else [])
        ax.set_title(name, loc="left")
        fig.colorbar(im, ax=ax, shrink=0.8)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_granularity_scales(metrics: pd.DataFrame, title: str = "") -> plt.Figure:
    """Granularity by scale and channel: agreement of mmse and inside-range rate.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Two panels (Cells compartment).
    """
    _style()
    d = metrics[(metrics["family"] == "Granularity") & (metrics["compartment"] == "Cells")].dropna(subset=["channel", "scale"])
    k = _k(metrics)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, ch in enumerate(dict.fromkeys(d["channel"])):
        g = d[d["channel"] == ch].groupby("scale").median(numeric_only=True)
        axes[0].plot(g.index, g["rho_mmse"], color=cmap(i), label=ch, lw=1)
        axes[0].plot(g.index, g["rho_sample"], color=cmap(i), lw=1, ls=":")
        axes[1].plot(g.index, g["spread"], color=cmap(i), lw=1)
        axes[2].plot(g.index, g["coverage"], color=cmap(i), lw=1)
    axes[0].set_title("per-cell rho (solid mmse, dotted sample)", loc="left")
    axes[1].set_title("uncertainty (spread)", loc="left")
    axes[2].set_title("original inside sample range", loc="left")
    axes[2].axhline(calibrated_coverage(k), color="black", ls="--", lw=0.8)
    for ax in axes:
        ax.set_xlabel("granularity scale (1 = finest)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=6)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_group_overview(metrics: pd.DataFrame, value: str, label: str, center: float | None = None,
                        fmt: str = "{:.2f}", cmap: str = "viridis",
                        vmin: float | None = None, vmax: float | None = None) -> plt.Figure:
    """Heatmap of one metric: groups (rows) by feature family (columns).

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of several groups (columns `experiment`, `group`).
    value : str
        Metric column; the median over features and compartments is shown.
    label : str
        Title.
    center : float or None
        Value at the centre of a diverging colour map, or None.
    fmt : str
        Format of the cell labels.
    cmap : str
        Colour map.
    vmin, vmax : float or None
        Colour limits; from the data if None.

    Returns
    -------
    matplotlib.figure.Figure
        The heatmap.
    """
    _style()
    fams = present_families(metrics)
    d = metrics.assign(row=metrics["experiment"] + " " + metrics["group"])
    t = d.pivot_table(index="row", columns="family", values=value, aggfunc="median")[fams]
    fig, ax = plt.subplots(figsize=(0.75 * len(fams) + 2.2, 0.28 * len(t) + 1.2))
    lo = np.nanmin(t.to_numpy()) if vmin is None else vmin
    hi = np.nanmax(t.to_numpy()) if vmax is None else vmax
    if center is not None:
        half = max(abs(hi - center), abs(center - lo), 1e-6)
        lo = center - half if vmin is None else lo
        hi = center + half if vmax is None else hi
        norm = TwoSlopeNorm(center, lo, hi)
        im = ax.imshow(t.to_numpy(), aspect="auto", cmap=cmap, norm=norm)
    else:
        im = ax.imshow(t.to_numpy(), aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    for (i, j), v in np.ndenumerate(t.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([family_label(f) for f in fams], rotation=40, ha="right")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index)
    ax.set_title(label, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_top_features(metrics: pd.DataFrame, n: int = 20, title: str = "",
                      families: list[str] | None = None) -> plt.Figure:
    """The features MicroSplit reproduces worst, with what the samples say.

    Features ranked by the per-cell agreement of mmse with the original (Spearman
    rho, lowest first). Per feature: rho of mmse with the original, of one sample
    with the original, and between two samples. A long green bar next to short
    blue and orange bars = the samples agree with each other but not with the
    original (confidently wrong).

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one group.
    n : int
        Number of features shown.
    title : str
        Figure title.
    families : list of str or None
        Families to rank; all but sub-object means if None.

    Returns
    -------
    matplotlib.figure.Figure
        Horizontal bars.
    """
    _style()
    if families is None:
        families = [f for f in FAMILIES if f != "Mean"]
    d = metrics[metrics["family"].isin(families)].dropna(subset=["rho_mmse"]).nsmallest(n, "rho_mmse")
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(d) + 1))
    y = np.arange(len(d))
    ax.barh(y - 0.27, d["rho_mmse"], height=0.26, color=MMSE, label="mmse vs original")
    ax.barh(y, d["rho_sample"], height=0.26, color=SAMPLE, label="sample vs original")
    ax.barh(y + 0.27, d["rho_between_samples"], height=0.26, color="#55A868", label="sample vs sample")
    ax.set_yticks(y)
    ax.set_yticklabels(d["compartment"] + " " + d["feature"], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("per-cell agreement (Spearman rho)")
    ax.set_xlim(min(0, d[["rho_mmse", "rho_sample"]].min().min()), 1)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_ranking_extremes(rank: pd.DataFrame, n: int = 20, title: str = "") -> plt.Figure:
    """Best and worst reproduced measurements of a `feature_ranking` table.

    Per row: error of mmse, error of one sample, and the uncertainty (spread of
    the samples), in units of the original cell-to-cell spread.

    Parameters
    ----------
    rank : pandas.DataFrame
        `posterior.feature_ranking` output.
    n : int
        Rows per panel.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Left: best n; right: worst n.
    """
    _style()
    name = rank.columns[0]
    parts = [("best reproduced", rank.head(n)), ("worst reproduced", rank.tail(n).iloc[::-1])]
    xmax = max(p[["error_mmse", "error_sample", "uncertainty"]].max().max() for _, p in parts) * 1.05
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.2 * n + 1.3), gridspec_kw={"wspace": 1.1})
    for ax, (label, d) in zip(axes, parts, strict=True):
        y = np.arange(len(d))
        ax.barh(y - 0.27, d["error_mmse"], height=0.26, color=MMSE, label="error of mmse")
        ax.barh(y, d["error_sample"], height=0.26, color=SAMPLE, alpha=0.6, label="error of one sample")
        ax.barh(y + 0.27, d["uncertainty"], height=0.26, color=SAMPLE, label="uncertainty (spread)")
        ax.set_yticks(y)
        ax.set_yticklabels(d["compartment"] + " " + d[name], fontsize=5.5)
        for tick, fam in zip(ax.get_yticklabels(), d["family"], strict=True):
            tick.set_color(FAMILY_COLOR.get(fam, "black"))
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xlabel("robust z")
        ax.set_title(label, loc="left")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3)
    if title:
        fig.suptitle(title, x=0.01, ha="left", y=1.04)
    return fig


def plot_most_uncertain(rank: pd.DataFrame, n: int = 20, title: str = "") -> plt.Figure:
    """Measurements where the five samples disagree most, with their error.

    Parameters
    ----------
    rank : pandas.DataFrame
        `posterior.feature_ranking` output.
    n : int
        Rows shown.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Left: spread and error; right: how often the original is inside the
        sample range.
    """
    _style()
    name = rank.columns[0]
    d = rank.nlargest(n, "uncertainty")
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.2 * n + 1.3), sharey=True,
                             gridspec_kw={"width_ratios": [2, 1], "wspace": 0.08})
    ax = axes[0]
    ax.barh(y - 0.2, d["uncertainty"], height=0.38, color=SAMPLE, label="uncertainty (spread)")
    ax.barh(y + 0.2, d["error_sample"], height=0.38, color=SAMPLE, alpha=0.45, label="error of one sample")
    ax.set_yticks(y)
    ax.set_yticklabels(d["compartment"] + " " + d[name], fontsize=5.5)
    for tick, fam in zip(ax.get_yticklabels(), d["family"], strict=True):
        tick.set_color(FAMILY_COLOR.get(fam, "black"))
    ax.invert_yaxis()
    ax.set_xlabel("robust z")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    ax = axes[1]
    ax.barh(y, d["inside_sample_range"], height=0.6, color="#999999")
    ax.axvline(4 / 6, color="black", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("original inside sample range")
    if title:
        fig.suptitle(title, x=0.01, ha="left", y=1.04)
    return fig


def plot_feature_map(rank: pd.DataFrame, n_labels: int = 6, title: str = "") -> plt.Figure:
    """Every measurement: how much MicroSplit changes it (x) and how uncertain it is (y).

    x: error (mean of mmse and one sample); y: spread of the samples; log scales.
    The diagonal marks uncertainty as large as the error. Labels: the measurements
    with the largest error and the largest uncertainty.

    Parameters
    ----------
    rank : pandas.DataFrame
        `posterior.feature_ranking` output.
    n_labels : int
        Labelled points per criterion.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The scatter plot.
    """
    _style()
    name = rank.columns[0]
    d = rank.assign(error=(rank["error_mmse"] + rank["error_sample"]) / 2)
    d = d[(d["error"] > 0) & (d["uncertainty"] > 0)]
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for fam in present_families(d):
        f = d[d["family"] == fam]
        ax.scatter(f["error"], f["uncertainty"], s=6, alpha=0.7, color=FAMILY_COLOR[fam], lw=0,
                   label=family_label(fam))
    lim = (min(d["error"].min(), d["uncertainty"].min()) / 1.2, max(d["error"].max(), d["uncertainty"].max()) * 1.2)
    ax.plot(lim, lim, color="black", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    labelled = pd.concat([d.nlargest(n_labels, "error"), d.nlargest(n_labels, "uncertainty"),
                          d.nsmallest(n_labels // 2, "error")]).drop_duplicates(["compartment", name])
    for _, r in labelled.iterrows():
        ax.annotate(f"{r['compartment'][:3]} {r[name]}", (r["error"], r["uncertainty"]), fontsize=4.5,
                    xytext=(-3, 2), textcoords="offset points", ha="right", color="#333333")
    ax.set_xlabel("how much MicroSplit changes it: error (robust z)")
    ax.set_ylabel("uncertainty: spread of the samples (robust z)")
    ax.text(0.03, 0.97, "uncertainty as large\nas the error: dashed line", transform=ax.transAxes,
            va="top", fontsize=6, color="#555555")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=2)
    if title:
        ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def plot_ranking_by_experiment(metrics: pd.DataFrame, rank: pd.DataFrame, n: int = 15,
                               value: str = "error", title: str = "") -> plt.Figure:
    """Best and worst measurements of the ranking, per experiment.

    Shows whether a measurement is good or bad in every experiment or only in
    some. Values: median over each experiment's groups and channels.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of several groups.
    rank : pandas.DataFrame
        `posterior.feature_ranking(metrics, "measurement")`.
    n : int
        Best and worst rows shown.
    value : {"error", "uncertainty"}
        Error (mean of mmse and one sample) or spread of the samples.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Heatmap: measurements (rows) by experiment (columns).
    """
    from .posterior import measurement_name

    _style()
    d = metrics.assign(
        measurement=[measurement_name(f, c) for f, c in zip(metrics["feature"], metrics["channels"], strict=True)],
        error=(metrics["rmse_mmse"] + metrics["rmse_sample"]) / 2,
        uncertainty=metrics["spread"],
    )
    order = rank if value == "error" else rank.sort_values("uncertainty_index")
    rows = pd.concat([order.head(n), order.tail(n)])
    keys = list(zip(rows["compartment"], rows["measurement"], strict=True))
    t = d.groupby(["compartment", "measurement", "experiment"])[value].median().unstack("experiment")
    t = t.reindex(pd.MultiIndex.from_tuples(keys))
    fig, ax = plt.subplots(figsize=(0.8 * t.shape[1] + 3.6, 0.2 * len(t) + 1.2))
    im = ax.imshow(t.to_numpy(), aspect="auto", cmap="magma_r" if value == "error" else "Oranges")
    for (i, j), v in np.ndenumerate(t.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if v > np.nanpercentile(t.to_numpy(), 75) else "black")
    ax.axhline(n - 0.5, color="black", lw=1)
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels(t.columns)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{c} {m}" for c, m in keys], fontsize=5.5)
    label = "best" if value == "error" else "least uncertain"
    other = "worst" if value == "error" else "most uncertain"
    ax.set_title((title + "\n" if title else "") + f"{value} per experiment: {n} {label} (top), {n} {other} (bottom)",
                 loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, path: str | Path) -> None:
    """Save a figure as PNG and PDF and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
