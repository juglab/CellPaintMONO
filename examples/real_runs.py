"""Reading and plotting the saved feature fidelity runs of the real data.

Every prediction run (mmse, sample_0 ... sample_4) was compared with the original
run per group (`examples/cellprofiler_runs/submit_fidelity.sh`); the tables are
in `<fidelity_root>/<run>/<experiment>/<group>/tables/`. Everything here reads those
tables only: no CellProfiler output is loaded and nothing is recomputed.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cellpaintmono.fidelity import pipeline, plotting
from cellpaintmono.fidelity.interactive import split_image_id
from cellpaintmono.fidelity.posterior_plots import FAMILY_COLOR, MMSE, SAMPLE, family_label

FIDELITY_ROOT = Path("/project/cell_paint_mono/fidelity/dataset")
RUNS_ROOT = Path("/project/cell_paint_mono/cellprofiler_runs")
RUNS = ["mmse"] + [f"sample_{i}" for i in range(5)]
COMPARTMENTS = ["Nuclei", "Cells", "Cytoplasm"]
# Groups run but left out of the analysis: cpg0000 is represented by its gene subset
# only, so that every experiment contributes one dataset (random_wells is a second
# sample of the same plates).
LEFT_OUT = {("cpg0000", "random_wells_A549"), ("cpg0000", "random_wells_U2OS")}
EXPERIMENT_COLOR = {"cpg0000": "#2F6FDB", "cpg0029": "#8C8C8C", "cpg0036": "#000000", "cpg0039": "#9DBDF2"}


def groups(runs_root: Path = RUNS_ROOT, run: str = "mmse", include_left_out: bool = False) -> pd.DataFrame:
    """The fidelity groups to analyse (from the run's `groups.tsv`).

    Parameters
    ----------
    runs_root : pathlib.Path
        CellProfiler runs root.
    run : str
        Run whose plan is read; all runs have the same groups.
    include_left_out : bool
        Also return the groups in `LEFT_OUT`.

    Returns
    -------
    pandas.DataFrame
        Columns include `experiment`, `group`, `config`.
    """
    table = pd.read_csv(Path(runs_root) / run / "fidelity" / "groups.tsv", sep="\t")
    if not include_left_out:
        keep = [(e, g) not in LEFT_OUT for e, g in zip(table["experiment"], table["group"], strict=True)]
        table = table[keep].reset_index(drop=True)
    return table


def group_dir(run: str, experiment: str, group: str, root: Path = FIDELITY_ROOT) -> Path:
    """Output folder of one fidelity run of one group."""
    return Path(root) / run / experiment / group


@lru_cache(maxsize=64)
def tables(run: str, experiment: str, group: str, root: Path = FIDELITY_ROOT) -> dict[str, pd.DataFrame]:
    """All saved tables of one fidelity run of one group (cached).

    Parameters
    ----------
    run, experiment, group : str
        The run and group.
    root : pathlib.Path
        Fidelity output root.

    Returns
    -------
    dict of str to pandas.DataFrame
        Tables by name (`pipeline.read_tables`).
    """
    return pipeline.read_tables(group_dir(run, experiment, group, root) / "tables")


def by(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """A table indexed by `column` (some tables are saved with it as their index)."""
    return table.set_index(column) if column in table.columns else table


@lru_cache(maxsize=1024)
def table(run: str, experiment: str, group: str, name: str, root: Path = FIDELITY_ROOT) -> pd.DataFrame:
    """One saved table of one fidelity run of one group (cached).

    Faster than `tables` when only a few small tables are needed.

    Parameters
    ----------
    run, experiment, group : str
        The run and group.
    name : str
        Table name, e.g. `profile_summary`.
    root : pathlib.Path
        Fidelity output root.

    Returns
    -------
    pandas.DataFrame
        The table, read like `pipeline.read_tables` does.
    """
    folder = group_dir(run, experiment, group, root) / "tables"
    indexed = json.loads((folder / pipeline.TABLE_INDEX).read_text()).get(name, False)
    return pd.read_csv(folder / f"{name}.csv", index_col=0 if indexed else None, keep_default_na=False,
                       na_values=[""], float_precision="round_trip")


def well_label_map(well_ids: list[str]) -> dict[str, str]:
    """Short labels for well ids (`plate_well`): the well alone if unique, else all."""
    wells = pd.Series(well_ids).str.rsplit("_", n=1).str[-1]
    if wells.is_unique:
        return dict(zip(well_ids, wells, strict=True))
    return {w: w for w in well_ids}


def report_figures(t: dict[str, pd.DataFrame], labels: tuple[str, str] = ("original", "MicroSplit")
                   ) -> dict[str, plt.Figure]:
    """The report figures of one run, drawn from its tables.

    The worked example needs the cells of one image and is not drawn here; the
    run saved it as `figures/worked_example.png`.

    Parameters
    ----------
    t : dict of str to pandas.DataFrame
        `tables(...)` output.
    labels : tuple of str
        Reference and test names.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        `segmentation`, `agreement`, `distortion`, `profiles`, `spread`.
    """
    plotting.use_style()
    corr = t["profile_correlation"]
    return {
        "segmentation": plotting.plot_segmentation(
            t["segmentation_per_image"], t["object_pairs"], t["primary_object_sizes"], "Nuclei", labels
        ),
        "agreement": plotting.plot_agreement(
            t["agreement_per_feature"], t["agreement_family"], t["agreement_examples"], "Cells", labels=labels
        ),
        "distortion": plotting.plot_distortion(
            t["distortion_per_feature"], t["distortion_well_channel"], t["multivariate_summary"], labels
        ),
        "profiles": plotting.plot_profiles(
            corr, t["profile_correlation_offset_removed"], t["profile_distances"], t["profile_summary"],
            well_label_map(list(corr.index)), labels
        ),
        "spread": plotting.plot_spread(t["spread_ratios"], t["spread_values"], "Cells", labels=labels),
    }


def group_overview(group_table: pd.DataFrame, run: str = "mmse") -> pd.DataFrame:
    """One row per group: data size, segmentation and headline fidelity numbers.

    Parameters
    ----------
    group_table : pandas.DataFrame
        `groups()` output.
    run : str
        Prediction run.

    Returns
    -------
    pandas.DataFrame
        Indexed by experiment and group.
    """
    rows = []
    for g in group_table.itertuples():
        t = {n: table(run, g.experiment, g.group, n) for n in
             ("segmentation_per_image", "profile_summary", "multivariate_summary", "agreement_per_feature")}
        seg = t["segmentation_per_image"]
        plates = split_image_id(seg["image_id"].to_numpy())["plate"].nunique()
        ps = t["profile_summary"].iloc[0]
        mv = by(t["multivariate_summary"], "compartment")
        rows.append({
            "experiment": g.experiment, "group": g.group, "plates": plates, "images": len(seg),
            "wells": int(ps.n_wells), "nuclei (original)": int(seg["n_ref"].sum()),
            "nuclei (prediction)": int(seg["n_test"].sum()),
            "matched": seg["n_matched"].sum() / seg["n_ref"].sum(),
            "median rho": t["agreement_per_feature"]["rho"].median(),
            "W / noise (Cells)": mv.loc["Cells", "ratio_to_noise"],
            "fraction of well (Cells)": mv.loc["Cells", "fraction_of_well"],
            "well found, offset removed": ps.hit_rate_offset_removed,
        })
    return pd.DataFrame(rows).set_index(["experiment", "group"])


def run_summary(group_table: pd.DataFrame, runs: list[str] = RUNS) -> pd.DataFrame:
    """Headline fidelity numbers of every run and group (long table).

    Parameters
    ----------
    group_table : pandas.DataFrame
        `groups()` output.
    runs : list of str
        Prediction runs.

    Returns
    -------
    pandas.DataFrame
        Columns `run`, `experiment`, `group`, `metric`, `value`.
    """
    rows = []
    for run in runs:
        for g in group_table.itertuples():
            t = {n: table(run, g.experiment, g.group, n) for n in
                 ("segmentation_per_image", "feature_group_summary", "agreement_per_feature",
                  "multivariate_summary", "spread_ratios", "profile_summary")}
            seg = t["segmentation_per_image"]
            fam = by(t["feature_group_summary"], "group")
            values = {
                "nuclei matched": seg["n_matched"].sum() / seg["n_ref"].sum(),
                "per-cell rho, median": t["agreement_per_feature"]["rho"].median(),
                "W / noise floor, Cells": by(t["multivariate_summary"], "compartment").loc[
                    "Cells", "ratio_to_noise"],
                "texture: distance / noise": fam.loc["Texture", "ratio_to_noise_all"]
                if "Texture" in fam.index else np.nan,
                "SD ratio, StdIntensity (median)": t["spread_ratios"]["sd_ratio_StdIntensity"].median(),
                "well found, offset removed": t["profile_summary"].iloc[0].hit_rate_offset_removed,
            }
            rows += [{"run": run, "experiment": g.experiment, "group": g.group, "metric": k, "value": v}
                     for k, v in values.items()]
    return pd.DataFrame(rows)


def plot_runs_by_group(summary: pd.DataFrame, better: dict[str, str] | None = None) -> plt.Figure:
    """mmse (blue diamond) and the five samples (orange dots) per group and metric.

    Parameters
    ----------
    summary : pandas.DataFrame
        `run_summary` output.
    better : dict of str to str, optional
        Metric to "higher" or "lower" (shown in the panel title).

    Returns
    -------
    matplotlib.figure.Figure
        One panel per metric, one row per group.
    """
    plotting.use_style()
    better = better or {}
    metrics = list(dict.fromkeys(summary["metric"]))
    rows = summary[["experiment", "group"]].drop_duplicates()
    labels = (rows["experiment"] + " " + rows["group"]).tolist()
    y = {lab: i for i, lab in enumerate(labels)}
    cols = 3
    nrow = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(nrow, cols, figsize=(10, 0.24 * len(labels) * nrow + 1.2 * nrow), sharey=True)
    for ax, metric in zip(axes.flat, metrics, strict=False):
        d = summary[summary["metric"] == metric].assign(row=lambda x: (x["experiment"] + " " + x["group"]).map(y))
        s = d[d["run"] != "mmse"]
        m = d[d["run"] == "mmse"]
        ax.scatter(s["value"], s["row"], s=10, color=SAMPLE, alpha=0.7, lw=0, label="samples")
        ax.scatter(m["value"], m["row"], s=22, marker="D", facecolor="none", edgecolor=MMSE, lw=1, label="mmse")
        hint = f" ({better[metric]} is better)" if metric in better else ""
        ax.set_title(metric + hint, loc="left")
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    for ax in axes.flat[len(metrics):]:
        ax.axis("off")
    axes.flat[0].set_yticks(range(len(labels)))
    axes.flat[0].set_yticklabels(labels)
    axes.flat[0].invert_yaxis()
    axes.flat[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def plot_experiment_comparison(group_table: pd.DataFrame, run: str = "mmse") -> plt.Figure:
    """Per-image distortion of the four experiments (all groups pooled).

    a: all features at once (multivariate, Cells), distance / noise floor per
    image. b: median fraction of a well-to-well difference per feature family and
    experiment. c: cumulative distribution of (a).

    Parameters
    ----------
    group_table : pandas.DataFrame
        `groups()` output.
    run : str
        Prediction run.

    Returns
    -------
    matplotlib.figure.Figure
        Three panels.
    """
    plotting.use_style()
    mv, dist = [], []
    for g in group_table.itertuples():
        t = {n: table(run, g.experiment, g.group, n) for n in ("multivariate_per_image", "distortion_per_feature")}
        mv.append(t["multivariate_per_image"].assign(experiment=g.experiment, group=g.group))
        dist.append(t["distortion_per_feature"].assign(experiment=g.experiment, group=g.group))
    mv = pd.concat(mv, ignore_index=True)
    mv["ratio"] = mv["distance"] / mv["noise"]
    dist = pd.concat(dist, ignore_index=True)
    names = sorted(mv["experiment"].unique())
    fig = plt.figure(figsize=(11, 6.5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])
    ax = fig.add_subplot(grid[0, 0])
    rng = np.random.default_rng(0)
    width = 0.8 / len(COMPARTMENTS)
    for i, n in enumerate(names):
        for j, comp in enumerate(COMPARTMENTS):
            d = mv[(mv["experiment"] == n) & (mv["compartment"] == comp)]["ratio"].dropna()
            x = i + (j - 1) * width
            ax.scatter(x + rng.uniform(-width / 4, width / 4, len(d)), d, s=2, alpha=0.3,
                       color=EXPERIMENT_COLOR.get(n, "#555555"), lw=0)
            ax.plot([x - width / 3, x + width / 3], [d.median()] * 2, color="#333333", lw=2)
            if i == 0:
                ax.text(x, -0.02, comp[:4], ha="center", va="top", fontsize=6, transform=ax.get_xaxis_transform())
    ax.axhline(1, color="0.5", ls="--", lw=0.8)
    ax.tick_params(axis="x", pad=9)
    n_img = mv[mv["compartment"] == "Cells"].groupby("experiment").size()
    ax.set_xticks(range(len(names)), [f"{n}\nn = {n_img.get(n, 0)} images" for n in names])
    ax.set_ylabel("distance / noise floor (1 = indistinguishable)")
    ax.set_title(f"a  All features at once, per image ({run}; dots = images, bars = medians)", loc="left")
    ax = fig.add_subplot(grid[:, 1])
    fams = [f for f in plotting.STRIP_FAMILIES if f in set(dist["family"])]
    medians = dist.groupby(["family", "experiment"])["fraction_of_well"].median().unstack().reindex(
        index=fams, columns=names)
    im = ax.imshow(medians.to_numpy(), cmap="RdBu_r", aspect="auto",
                   norm=plt.matplotlib.colors.TwoSlopeNorm(1.0, min(0.0, np.nanmin(medians.to_numpy())),
                                                           max(2.0, np.nanmax(medians.to_numpy()))))
    for (r, c), v in np.ndenumerate(medians.to_numpy()):
        if np.isfinite(v):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(fams)), [family_label(f) for f in fams])
    fig.colorbar(im, ax=ax, fraction=0.05)
    ax.set_title("b  Median fraction of a well-to-well difference\n(1 = as large as switching wells)", loc="left")
    ax = fig.add_subplot(grid[1, 0])
    for n in names:
        x = np.sort(mv.loc[(mv["experiment"] == n) & (mv["compartment"] == "Cells"), "ratio"].dropna().to_numpy())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), color=EXPERIMENT_COLOR.get(n, "#555555"), label=n)
    ax.axvline(1, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("distance / noise floor, Cells")
    ax.set_ylabel("cumulative fraction of images")
    ax.set_title("c  Distribution over images", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- interactive


def feature_agreement_runs(experiment: str, group: str, runs: list[str] = RUNS) -> go.Figure:
    """Per-cell agreement (Spearman rho over all matched cells) of every feature.

    One dot per feature and compartment, grouped by family (colour = family,
    shape = compartment). The menu picks the run; hover shows the feature and its
    rho in every run.

    Parameters
    ----------
    experiment, group : str
        The group.
    runs : list of str
        Prediction runs.

    Returns
    -------
    plotly.graph_objects.Figure
        The strip plot.
    """
    keys = ["compartment", "feature", "family", "channel"]
    merged = None
    for run in runs:
        a = table(run, experiment, group, "agreement_per_feature")[keys + ["rho", "n_pairs"]]
        a = a.rename(columns={"rho": run, "n_pairs": f"n_{run}"})
        merged = a if merged is None else merged.merge(a, on=keys, how="outer")
    d = merged.dropna(subset=[runs[0]]).reset_index(drop=True)
    fams = [f for f in FAMILY_COLOR if f in set(d["family"])]
    pos = {f: i for i, f in enumerate(fams)}
    rng = np.random.default_rng(0)
    d["x"] = (d["family"].map(pos) + rng.uniform(-0.35, 0.35, len(d))).round(3)
    rho_text = d[runs].round(3).astype(str).apply(lambda r: "<br>".join(f"{k}: {v}" for k, v in r.items()), axis=1)
    custom = np.column_stack([d["feature"], d["compartment"], d["family"].map(family_label),
                              d["channel"].fillna("-"), rho_text, d[f"n_{runs[0]}"]])
    hover = ("<b>%{customdata[1]} %{customdata[0]}</b><br>%{customdata[2]}, channel %{customdata[3]}<br>"
             "%{customdata[5]} matched cells<br>rho vs original:<br>%{customdata[4]}<extra></extra>")
    symbols = {"Nuclei": "circle", "Cells": "square", "Cytoplasm": "diamond"}
    fig = go.Figure()
    parts = []
    for comp, sym in symbols.items():
        c = d[d["compartment"] == comp]
        if c.empty:
            continue
        parts.append(c)
        fig.add_trace(go.Scattergl(
            x=c["x"], y=c[runs[0]].round(3), mode="markers", name=comp, hovertemplate=hover,
            customdata=custom[c.index], marker={"size": 5, "symbol": sym, "opacity": 0.6,
                                                "color": [FAMILY_COLOR.get(f, "#999") for f in c["family"]]},
        ))
    buttons = [{"label": run, "method": "update",
                "args": [{"y": [c[run].round(3).tolist() for c in parts]},
                         {"title.text": f"{experiment} {group}: per-cell rho per feature, {run} vs original"}]}
               for run in runs]
    fig.update_layout(
        title=f"{experiment} {group}: per-cell rho per feature, {runs[0]} vs original",
        yaxis_title="Spearman rho over matched cells", width=900, height=500, template="simple_white",
        xaxis={"tickmode": "array", "tickvals": list(pos.values()), "ticktext": [family_label(f) for f in fams]},
        legend_title_text="compartment (colour = family)",
        updatemenus=[{"buttons": buttons, "x": 1.0, "xanchor": "right", "y": 1.15, "yanchor": "top"}],
    )
    return fig


def image_counts(experiment: str, group: str, run: str = "mmse") -> go.Figure:
    """Nuclei per image, original (x) against prediction (y), one dot per image.

    Hover: plate, well, site, counts, matched nuclei, median centroid shift.

    Parameters
    ----------
    experiment, group, run : str
        The group and prediction run.

    Returns
    -------
    plotly.graph_objects.Figure
        The scatter plot.
    """
    seg = table(run, experiment, group, "segmentation_per_image")
    where = split_image_id(seg["image_id"].to_numpy())
    custom = np.column_stack([where["plate"], where["well"], where["site"], seg["n_matched"],
                              seg["median_shift_px"].round(2), (100 * seg["count_change"]).round(1)])
    hover = ("plate %{customdata[0]}<br>well %{customdata[1]}, site %{customdata[2]}<br>"
             "nuclei: original %{x}, prediction %{y}<br>matched %{customdata[3]}<br>"
             "median shift %{customdata[4]} px<br>count change %{customdata[5]}%<extra></extra>")
    plates = where["plate"].astype("category")
    fig = go.Figure(go.Scattergl(
        x=seg["n_ref"], y=seg["n_test"], mode="markers", customdata=custom, hovertemplate=hover,
        marker={"size": 5, "opacity": 0.6, "color": plates.cat.codes, "colorscale": "Turbo"},
    ))
    top = float(max(seg["n_ref"].max(), seg["n_test"].max()))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", hoverinfo="skip", showlegend=False,
                             line={"color": "black", "dash": "dash", "width": 1}))
    fig.update_layout(title=f"{experiment} {group}: nuclei per image, {run} (colour = plate)",
                      xaxis_title="nuclei, original", yaxis_title=f"nuclei, {run}", width=600, height=550,
                      template="simple_white", showlegend=False)
    return fig


def image_distances(experiment: str, group: str, runs: list[str] = RUNS) -> go.Figure:
    """All features at once: distance / noise floor per image and compartment.

    Hover: plate, well, site, distance, noise and p-value; the menu picks the run.

    Parameters
    ----------
    experiment, group : str
        The group.
    runs : list of str
        Prediction runs.

    Returns
    -------
    plotly.graph_objects.Figure
        The strip plot.
    """
    fig = go.Figure()
    rng = np.random.default_rng(0)
    n_comp = 0
    for v, run in enumerate(runs):
        mv = table(run, experiment, group, "multivariate_per_image")
        n_comp = 0
        for i, comp in enumerate(COMPARTMENTS):
            d = mv[mv["compartment"] == comp]
            if d.empty:
                continue
            n_comp += 1
            where = split_image_id(d["image_id"].to_numpy())
            custom = np.column_stack([where["plate"], where["well"], where["site"], d["distance"].round(2),
                                      d["noise"].round(2), d["p_value"].round(3)])
            fig.add_trace(go.Scattergl(
                x=(i + rng.uniform(-0.3, 0.3, len(d))).round(3), y=(d["distance"] / d["noise"]).round(3),
                mode="markers", name=comp, visible=v == 0, showlegend=False, customdata=custom,
                marker={"size": 4, "opacity": 0.5, "color": MMSE if run == "mmse" else SAMPLE},
                hovertemplate=("plate %{customdata[0]}<br>well %{customdata[1]}, site %{customdata[2]}<br>"
                               "W %{customdata[3]}, noise %{customdata[4]}<br>ratio %{y:.2f}<br>"
                               "p %{customdata[5]}<extra></extra>"),
            ))
    buttons = [{"label": run, "method": "update",
                "args": [{"visible": [k // n_comp == v for k in range(len(fig.data))]},
                         {"title.text": f"{experiment} {group}: all features at once per image, {run}"}]}
               for v, run in enumerate(runs)]
    fig.add_hline(y=1, line_dash="dash", line_color="grey")
    fig.update_layout(
        title=f"{experiment} {group}: all features at once per image, {runs[0]}",
        yaxis_title="distance / noise floor (1 = indistinguishable)", width=700, height=480,
        template="simple_white",
        xaxis={"tickmode": "array", "tickvals": list(range(len(COMPARTMENTS))), "ticktext": COMPARTMENTS},
        updatemenus=[{"buttons": buttons, "x": 1.0, "xanchor": "right", "y": 1.15, "yanchor": "top"}],
    )
    return fig


def well_pair_distances(experiment: str, group: str, run: str = "mmse") -> go.Figure:
    """Distance between two wells' profiles, original (x) against prediction (y).

    One dot per pair of wells; hover shows the two wells. On the diagonal the
    prediction keeps the distances between wells.

    Parameters
    ----------
    experiment, group, run : str
        The group and prediction run.

    Returns
    -------
    plotly.graph_objects.Figure
        The scatter plot.
    """
    d = table(run, experiment, group, "profile_distances")
    custom = np.column_stack([d["well_a"], d["well_b"]])
    fig = go.Figure(go.Scattergl(
        x=d["ref_distance"].round(2), y=d["test_distance"].round(2), mode="markers", customdata=custom,
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>original %{x}, prediction %{y}<extra></extra>",
        marker={"size": 4, "opacity": 0.4, "color": MMSE},
    ))
    top = float(max(d["ref_distance"].max(), d["test_distance"].max()))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", hoverinfo="skip", showlegend=False,
                             line={"color": "black", "dash": "dash", "width": 1}))
    fig.update_layout(title=f"{experiment} {group}: distance between well profiles, {run}",
                      xaxis_title="original", yaxis_title=run, width=600, height=550, template="simple_white",
                      showlegend=False)
    return fig
