"""cpg0036 three-way helpers for the *_3way notebooks: file pick, series, feature rules, seed
spread, UMAP projection and figures. The analysis is the authors' (UTIL), called unchanged.

Series: original_full (published, all plates), original_full_b1001 (published, B1001 wells the
subsets have), original_subset (raw subset images), microsplit_predicted_subset (MicroSplit mmse).
"""

from __future__ import annotations

import contextlib
import glob
import io
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "original_notebooks"))

import utility_functions as UTIL  # noqa: E402  (the authors' helpers, commit 3e2c351)
from cellpaintmono.plotting import figure_style as ns  # noqa: E402
from cellpaintmono.plotting.three_way import SERIES_ORDER  # noqa: E402
from cellpaintmono.profiling.compare_selection import compare  # noqa: E402

FULL, SUBSET, PREDICTED = SERIES_ORDER
FULL_B1001 = "original_full_b1001"
SERIES = [FULL, FULL_B1001, SUBSET, PREDICTED]
LABELS = {**ns.SERIES_LABELS, FULL_B1001: "Original (full), B1001 wells"}
RGB = {**ns.SERIES_RGB, FULL_B1001: (0, 158, 115)}
DASH = {FULL: "solid", FULL_B1001: "dot", SUBSET: "solid", PREDICTED: "solid"}

ZENODO = Path("/project/cell_paint_mono/cpg0036-EU-OS-bioactives/zenodo_14776021/Profile_Analysis_Results")
THREE_WAY = Path("/project/cell_paint_mono/downstream_reproduction/cpg0036/three_way")
TEST_FOVS = Path("/project/cell_paint_mono/claude/cpg0036-EU-OS-bioactives/data_for_unmixing")
INPUT_PATH = {  # the authors' input_path per series
    FULL: str(ZENODO / "results") + "/",
    FULL_B1001: str(ZENODO / "results") + "/",
    SUBSET: str(THREE_WAY / SUBSET / "results") + "/",
    PREDICTED: str(THREE_WAY / PREDICTED / "results") + "/",
}
DATASETS = ["FMP_U2OS", "FMP_HepG2", "IMTM_HepG2", "MEDINA_HepG2", "USC_HepG2"]
TITLES = {"FMP_U2OS": "FMP U2OS", "FMP_HepG2": "FMP HepG2", "IMTM_HepG2": "IMTM HepG2",
          "MEDINA_HepG2": "MEDINA HepG2", "USC_HepG2": "USC HepG2"}
HEPG2_SITES = ["FMP", "IMTM", "MEDINA", "USC"]
PLATE = "B1001"
FIELDS = {"full": 9, "subset": 4}  # fields of view per well: published / imaged in the subsets
SCALE = FIELDS["full"] / FIELDS["subset"]
SEED = 0
SEEDS = range(10)
# Fig 3E site colours: seaborn default palette, as in the paper
SITE_COLORS = {"FMP": "rgb(31,119,180)", "IMTM": "rgb(255,127,14)", "MEDINA": "rgb(44,160,44)",
               "USC": "rgb(214,39,40)"}


def label(series: str) -> str:
    return LABELS[series]


def color(series: str, alpha: float = 1.0) -> str:
    return ns.rgba(RGB[series], alpha)


def out_dir(series: str) -> str:
    path = THREE_WAY / series / "results_3way"
    path.mkdir(parents=True, exist_ok=True)
    return str(path) + "/"


def latest(input_path: str, name: str) -> str:
    """The authors' file pick: newest file (by ctime) matching '/*[0-9]_' + name."""
    files = glob.glob(input_path + "/*[0-9]_" + name)
    if not files:
        raise FileNotFoundError(f"no {name} in {input_path}")
    return max(files, key=os.path.getctime)


# ------------------------------------------------------------------ inputs


def subset_wells(dataset: str) -> pd.DataFrame:
    """(Metadata_Batch, Metadata_Well) of plate B1001 present in both subset series."""
    sets = []
    for series in [SUBSET, PREDICTED]:
        df = pd.read_csv(latest(INPUT_PATH[series], f"{dataset}_norm.csv"),
                         usecols=["Metadata_Batch", "Metadata_Well"])
        sets.append(set(map(tuple, df[["Metadata_Batch", "Metadata_Well"]].values)))  # usecols keeps file order
    both = sorted(set.intersection(*sets))
    return pd.DataFrame(both, columns=["Metadata_Batch", "Metadata_Well"])


# Deviation D-36-1 (docs/downstream_deviations.md, decided 2026-12-16): at IMTM the published rows
# labelled B1001 R4 are plate B1007 R4 and vice versa (wet-lab swap, Gallery README
# IMTM/images/2022_03_31_Batch6_HepG2/images/README.txt; images corrected 2026-02-19, after the
# profiles were made). Our R4 images match published B1007 R4 (cell counts r 0.98 vs 0.12; all 54
# wells match best at the same B1007 well). "Original (full), B1001 wells" therefore takes the
# measurements of published B1007 R4 (same well) for IMTM B1001 R4, keeping B1001's layout
# (compound, concentration). Original (full) itself keeps the published files unchanged.
SWAPPED = {"IMTM_HepG2": ("R4", "B1007")}  # dataset -> (batch, plate whose rows hold B1001's cells)
LAYOUT = ["Metadata_EOS", "Metadata_Concentration", "Metadata_Plate", "Metadata_Batch", "Metadata_Partner",
          "Metadata_Well"]


def unswap(full: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """B1001 rows of a published well-level table with the IMTM R4 swap undone (D-36-1)."""
    b1001 = full[full["Metadata_Plate"].astype(str) == PLATE]
    if dataset not in SWAPPED:
        return b1001
    batch, other = SWAPPED[dataset]
    swapped = b1001["Metadata_Batch"] == batch
    layout = [c for c in LAYOUT if c in full.columns]
    measured = [c for c in full.columns if c not in layout]
    source = full[(full["Metadata_Plate"].astype(str) == other) & (full["Metadata_Batch"] == batch)]
    fixed = b1001.loc[swapped, layout].merge(source[["Metadata_Well"] + measured], on="Metadata_Well", how="inner")
    return pd.concat([b1001[~swapped], fixed[full.columns]], ignore_index=True)


def restrict_to_subset(full: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Published rows of plate B1001 for the wells both subsets have (like-with-like series); at
    IMTM with the R4 plate swap undone (D-36-1)."""
    wells = subset_wells(dataset).assign(_keep=True)
    out = unswap(full, dataset).merge(
        wells, on=["Metadata_Batch", "Metadata_Well"], how="inner")
    return out.drop(columns="_keep")[full.columns].reset_index(drop=True)


def load(series: str, dataset: str, name: str = "norm.csv") -> pd.DataFrame:
    """A series' `<date>_<dataset>_<name>` file, picked the authors' way."""
    df = pd.read_csv(latest(INPUT_PATH[series], f"{dataset}_{name}"))
    if series == FULL_B1001:
        df = restrict_to_subset(df, dataset)
    return df


ANNOTATION = ZENODO / "annotations" / "2023-05-23_Annotation_Bioactives_U2OS_Corrected.csv"


def library_compounds(series: str, dataset: str) -> set[str]:
    """The compounds a series should have (deviation note D-36-3): Original (full) the whole library
    (the authors' annotation file, as in 5_Missing_Toxicity); the other series the compounds of the
    subset design (published B1001 wells of the test FOV list)."""
    if series == FULL:
        return set(pd.read_csv(ANNOTATION, usecols=["Metadata_EOS"])["Metadata_EOS"])
    fov = pd.concat([pd.read_csv(TEST_FOVS / f"allsites_{line}_test" / "test_fovs.csv",
                                 usecols=["plate_id", "well"]) for line in ["HepG2", "U2OS"]])
    fov = fov[fov["plate_id"].str.rsplit("_", n=2).str[0] == dataset]
    design = pd.DataFrame({"Metadata_Batch": fov["plate_id"].str.split("_").str[-1], "Metadata_Well": fov["well"]})
    full = pd.read_csv(latest(INPUT_PATH[FULL], f"{dataset}_norm.csv"),
                       usecols=["Metadata_Plate", "Metadata_Batch", "Metadata_Well", "Metadata_EOS"])
    full = full[full["Metadata_Plate"].astype(str) == PLATE].merge(design.drop_duplicates(), how="inner")
    return set(full["Metadata_EOS"])


def missing_wells() -> pd.DataFrame:
    """Wells of the subset design (the test FOV list) that a subset series does not have, and why."""
    fov = pd.concat([pd.read_csv(TEST_FOVS / f"allsites_{line}_test" / "test_fovs.csv",
                                 usecols=["plate_id", "well", "site"]) for line in ["HepG2", "U2OS"]])
    fov["dataset"] = fov["plate_id"].str.rsplit("_", n=2).str[0]
    fov["Metadata_Batch"] = fov["plate_id"].str.split("_").str[-1]
    rows = []
    for dataset in DATASETS:
        design = sorted(set(fov.loc[fov["dataset"] == dataset, "well"]))
        full = pd.read_csv(latest(INPUT_PATH[FULL], f"{dataset}_norm.csv"),
                           usecols=["Metadata_Plate", "Metadata_Batch", "Metadata_Well", "Metadata_Object_Count",
                                    "Metadata_EOS"])
        full = full[full["Metadata_Plate"].astype(str) == PLATE]
        have = {}
        for series in [SUBSET, PREDICTED]:
            df = pd.read_csv(latest(INPUT_PATH[series], f"{dataset}_norm.csv"),
                             usecols=["Metadata_Batch", "Metadata_Well"])
            have[series] = set(map(tuple, df[["Metadata_Batch", "Metadata_Well"]].values))
        for batch in ["R1", "R2", "R3", "R4"]:
            imaged = fov[(fov["dataset"] == dataset) & (fov["Metadata_Batch"] == batch)]
            for well in design:
                missing = [s for s in [SUBSET, PREDICTED] if (batch, well) not in have[s]]
                if not missing:
                    continue
                n_fov = int((imaged["well"] == well).sum())
                pub = full[(full["Metadata_Batch"] == batch) & (full["Metadata_Well"] == well)]
                if n_fov == 0:
                    why = "no image of this well in the subset (not in the test FOV list)"
                else:
                    why = "imaged, but no cell left after our cell filter (blank/inf + HBOS)"
                rows.append({
                    "dataset": dataset, "replicate": batch, "well": well,
                    "missing in": " + ".join(label(s) for s in missing),
                    "test FOVs": n_fov, "reason": why,
                    "in published file": len(pub) > 0,
                    "published compound": pub["Metadata_EOS"].iloc[0] if len(pub) else "",
                    "published cells": int(pub["Metadata_Object_Count"].iloc[0]) if len(pub) else np.nan,
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ feature selection


def feature_rules(data: pd.DataFrame, kept: list[str], variance_freq_cut=0.1, variance_unique_cut=0.1,
                  outlier_cutoff=100) -> pd.DataFrame:
    """Which step of UTIL.feature_reduction removed each feature (columns `feature`, `rule`).
    Repeats steps 1-3; whatever survives them but is not in `kept` went in step 4 (correlation)."""
    import pycytominer

    rows = []
    feats0 = UTIL.get_feature_vector(data)
    dropna = data.drop(columns=data.columns[(data.isnull()).any()])
    f1 = UTIL.get_feature_vector(dropna)
    rows += [(f, "drop_na_columns") for f in feats0 if f not in set(f1)]
    var = pycytominer.feature_select(profiles=dropna, features=f1, samples="all", operation="variance_threshold",
                                     freq_cut=variance_freq_cut, unique_cut=variance_unique_cut)
    f2 = UTIL.get_feature_vector(var)
    rows += [(f, "variance_threshold") for f in f1 if f not in set(f2)]
    out = pycytominer.feature_select(profiles=var, features=f2, samples="all", operation="drop_outliers",
                                     outlier_cutoff=outlier_cutoff)
    f3 = UTIL.get_feature_vector(out)
    rows += [(f, "drop_outliers") for f in f2 if f not in set(f3)]
    kept_set = set(kept)
    rows += [(f, "correlation_threshold") for f in f3 if f not in kept_set]
    extra = kept_set - set(f3)
    if extra:
        raise AssertionError(f"{len(extra)} kept features not explained by steps 1-3")
    return pd.DataFrame(rows, columns=["feature", "rule"])


def rule_counts(rules: dict[str, pd.DataFrame], kept: dict[str, list[str]], n_start: int) -> pd.DataFrame:
    """Features left after each step, per series (as the authors' Suppl_FeatureReduction tables)."""
    table = {}
    for series, r in rules.items():
        counts = r["rule"].value_counts()
        left = n_start
        col = {"start": n_start}
        for step in ["drop_na_columns", "variance_threshold", "drop_outliers", "correlation_threshold"]:
            left -= int(counts.get(step, 0))
            col[f"after {step}"] = left
        assert left == len(kept[series]), (series, left, len(kept[series]))
        table[label(series)] = col
    return pd.DataFrame(table)


def selection_comparison(kept: dict[str, list[str]], rules: dict[str, pd.DataFrame]):
    """Counts against Original (full) and its B1001 wells, and a table of features not kept by all."""
    measurable = sorted(set().union(*(set(kept[s]) | set(rules[s]["feature"]) for s in [SUBSET, PREDICTED])))
    by_full = compare({s: kept[s] for s in [FULL, SUBSET, PREDICTED]}, measurable=measurable,
                      dropped={s: rules[s] for s in rules}, reference=FULL)
    by_b1001 = compare({s: kept[s] for s in [FULL_B1001, SUBSET, PREDICTED]}, measurable=measurable,
                       dropped={s: rules[s] for s in rules}, reference=FULL_B1001)
    counts = pd.concat([by_full.counts, by_b1001.counts]).drop_duplicates("comparison").reset_index(drop=True)
    for key in sorted(SERIES, key=len, reverse=True):  # longest key first (original_full_b1001)
        counts["comparison"] = counts["comparison"].str.replace(key, label(key), regex=False)
    from cellpaintmono.profiling.compare_selection import describe_feature

    sets = {s: set(kept[s]) for s in SERIES}
    every = sorted(set().union(*sets.values()))
    rule_of = {s: rules[s].set_index("feature")["rule"].to_dict() for s in SERIES}
    rows = []
    for f in every:
        if all(f in sets[s] for s in SERIES):
            continue
        row = {"feature": f, **describe_feature(f)}
        row["compartment"] = f.split("_")[0]
        for s in SERIES:
            row[f"kept: {label(s)}"] = f in sets[s]
        for s in SERIES:
            row[f"removed by: {label(s)}"] = rule_of[s].get(f, "")
        rows.append(row)
    return counts, pd.DataFrame(rows)


# ------------------------------------------------------------------ randomness


@contextlib.contextmanager
def quiet():
    """Hide printed output and matplotlib figures of the authors' functions (display only)."""
    import matplotlib.pyplot as plt

    show, save = plt.show, plt.savefig
    plt.show = lambda *a, **k: None
    plt.savefig = lambda *a, **k: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        plt.show, plt.savefig = show, save
        plt.close("all")


def null_replicating_fast(df: pd.DataFrame, n_samples: int, n_replicates: int, metadata_compound_name: str) -> list:
    """UTIL.corr_between_non_replicates_CP with the same random draws, without per-draw pandas copies."""
    df = df.reset_index(drop=True)
    x = df.loc[:, UTIL.get_feature_vector(df)].to_numpy()
    names = df[metadata_compound_name].to_numpy()
    idx = [_ for _ in range(len(df))]
    null_corr = []
    while len(null_corr) < n_samples:
        compounds = random.choices(idx, k=n_replicates)
        if len(pd.unique(names[compounds])) == n_replicates:
            corr = np.corrcoef(x[compounds])
            np.fill_diagonal(corr, np.nan)
            null_corr.append(np.nanmedian(corr))
    return null_corr


def percent_replicating(signal, null):
    """UTIL.remove_non_reproducible's percent: percent_score(right) with the 0.6 cap."""
    prop, value_95 = UTIL.percent_score(null, signal, how="right")
    if value_95 > 0.6:
        value_95 = np.float64(0.6)
        prop = np.mean((signal > value_95).astype(float)) * 100
    return float(prop), float(value_95)


def null_pairing_fast(m1_df, m2_df, m1, m2, metadata_common, metadata_perturbation, n_samples, option):
    """UTIL.null_correlation_between_modalities with the same random draws, on arrays and cached."""
    common = list(np.intersect1d(list(m1_df[metadata_common]), list(m2_df[metadata_common])))
    merged = pd.concat([m1_df, m2_df], ignore_index=False, join="inner")
    col = "Metadata_Partner" if option == "partner_site" else "Metadata_Cell_type"
    sides = [merged[merged[col] == m1], merged[merged[col] == m2]]
    groups = []
    for side in sides:
        feats = UTIL.get_featurecols(side)
        g = {}
        for name in common:
            sub = side.loc[side[metadata_common] == name]
            g[name] = [sub.loc[sub[metadata_perturbation] == smp, feats].to_numpy()
                       for smp in sub[metadata_perturbation].unique()]
        groups.append(g)
    cache, null = {}, []
    while len(null) < n_samples:
        p = random.choices(common, k=2)
        key = (p[0], p[1])
        if key not in cache:
            vals = []
            for a in groups[0][p[0]]:
                for b in groups[1][p[1]]:
                    corr = np.corrcoef(a, b)[0:len(a), len(a):]
                    vals.append(np.nanmedian(corr))
            cache[key] = vals
        null.extend(cache[key])
    return null


def replicating_spread(jobs: dict, seeds=None) -> pd.DataFrame:
    """Percent replicating per seed. jobs: key -> (data, kwargs of remove_non_reproducible)."""
    rows = []
    for key, (data, kw) in jobs.items():
        signal, _ = UTIL.corr_between_replicates_CP(data, kw["ID_col"])
        for seed in (SEEDS if seeds is None else seeds):
            random.seed(seed)
            null = null_replicating_fast(data, kw["n_samples"], kw["n_replicates"], kw["ID_col"])
            rows.append((key, seed, *percent_replicating(signal, null)))
    return pd.DataFrame(rows, columns=["key", "seed", "percent", "threshold"])


def pairing_spread(jobs: dict, seeds=None) -> pd.DataFrame:
    """Percent pairing per seed (10,000 null draws).
    jobs: key -> (modality_1_df, modality_2_df, modality_1, modality_2, metadata_perturbation, option)."""
    rows = []
    for key, j in jobs.items():
        signal = UTIL.correlation_between_modalities(j[0], j[1], j[2], j[3], "Metadata_EOS", j[4], j[5])
        for seed in (SEEDS if seeds is None else seeds):
            random.seed(seed)
            null = null_pairing_fast(j[0], j[1], j[2], j[3], "Metadata_EOS", j[4], 10000, j[5])
            percent, value_95 = UTIL.percent_score(null, signal, how="right")
            rows.append((key, seed, float(percent), float(value_95)))
    return pd.DataFrame(rows, columns=["key", "seed", "percent", "threshold"])


def spread_summary(spread: pd.DataFrame) -> pd.DataFrame:
    return spread.groupby("key")["percent"].agg(["min", "max"]).round(1)


# ------------------------------------------------------------------ UMAP (decision D4)


def umap_fit_project(fit_data: pd.DataFrame, project: dict[str, pd.DataFrame]):
    """UTIL.UMAP_proj fitted on `fit_data`; the other tables are placed in it with .transform.
    Returns (fitted table, {key: placed table})."""
    from sklearn.preprocessing import StandardScaler
    from umap import UMAP

    data = fit_data.reset_index(drop=True)
    features = UTIL.get_feature_vector(data)
    meta = list(set(data.columns) - set(features))
    scaler = StandardScaler().fit(data.loc[:, features])
    x = pd.DataFrame(scaler.transform(data.loc[:, features]),
                     columns=["feature" + str(i) for i in range(len(features))])
    umap = UMAP(n_components=2, init="random", random_state=0)
    proj = umap.fit_transform(x)
    fitted = pd.merge(data.loc[:, meta], pd.DataFrame(proj, columns=["Axis 1", "Axis 2"]),
                      left_index=True, right_index=True)
    placed = {}
    for key, other in project.items():
        other = other.reset_index(drop=True)
        xo = pd.DataFrame(scaler.transform(other.loc[:, features]), columns=x.columns)
        po = umap.transform(xo)
        placed[key] = pd.merge(other.loc[:, [c for c in other.columns if c not in features]],
                               pd.DataFrame(po, columns=["Axis 1", "Axis 2"]), left_index=True, right_index=True)
    return fitted, placed


# ------------------------------------------------------------------ figures


def _hist_lines(values, bins):
    counts, edges = np.histogram(values, bins=bins)
    pct = 100 * counts / max(len(values), 1)
    x = np.repeat(edges, 2)[1:-1]
    y = np.repeat(pct, 2)
    return np.r_[edges[0], x, edges[-1]], np.r_[0, y, 0]


def cell_number_histograms(counts: pd.DataFrame, title: str, series=SERIES, xmax=None):
    """Fig 3A, series as outlines; y = % of wells, as the series have 220 to 10,700 wells."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(DATASETS), subplot_titles=[TITLES[d] for d in DATASETS],
                        shared_yaxes=True, horizontal_spacing=0.025)
    top = xmax or float(counts["cells"].quantile(0.999))
    bins = np.linspace(0, top, 41)
    for c, dataset in enumerate(DATASETS, start=1):
        for s in series:
            v = counts.loc[(counts["dataset"] == dataset) & (counts["series"] == s), "cells"].clip(upper=top)
            x, y = _hist_lines(v, bins)
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=label(s), legendgroup=s, showlegend=c == 1,
                                     line=dict(color=color(s), width=ns.LINE_PT, dash=DASH[s])), row=1, col=c)
        fig.update_xaxes(range=[0, top], tickangle=90, nticks=4, row=1, col=c)
    fig.update_yaxes(title="% of wells", row=1, col=1)
    fig.update_layout(title=title, margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(24)))
    fig.add_annotation(text="Cells per well", x=0.5, xref="paper", y=-ns.mm(11) / ns.mm(40), yref="paper",
                       showarrow=False, yanchor="top")
    ns.legend_below(fig, below_mm=15, height_mm=70)
    return ns.apply(fig)


def control_boxes(counts: pd.DataFrame, title: str, series=SERIES):
    """Fig 3B: cells per control well, one box per series and control."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    order = ["DMSO", "Tetrandrine", "Nocodazole"]
    fig = make_subplots(rows=1, cols=len(DATASETS), subplot_titles=[TITLES[d] for d in DATASETS],
                        shared_yaxes=True, horizontal_spacing=0.02)
    ctrl = counts[counts["Metadata_EOS"].isin(order)]
    for c, dataset in enumerate(DATASETS, start=1):
        for s in series:
            d = ctrl[(ctrl["dataset"] == dataset) & (ctrl["series"] == s)]
            fig.add_trace(go.Box(x=d["Metadata_EOS"], y=d["cells"], name=label(s), legendgroup=s,
                                 showlegend=c == 1, marker=dict(color=color(s), size=1.5),
                                 line=dict(color=color(s), width=ns.LINE_PT),
                                 fillcolor=color(s, 0.15 if s == FULL_B1001 else 0.35),
                                 boxpoints="outliers", offsetgroup=s, alignmentgroup=f"c{c}"), row=1, col=c)
        fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=90, row=1, col=c)
    fig.update_yaxes(title="Cells per well", rangemode="tozero", row=1, col=1)
    fig.update_layout(boxmode="group", boxgap=0.2, boxgroupgap=0.05, title=title,
                      margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(26)))
    ns.legend_below(fig, below_mm=19, height_mm=75)
    return ns.apply(fig)


def per_well_scatter(merged: pd.DataFrame, title: str):
    """Cells per well, subset (x 9/4) against the published count of the same well."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(DATASETS), subplot_titles=[TITLES[d] for d in DATASETS],
                        horizontal_spacing=0.035)
    top = float(max(merged["published"].max(), merged["scaled"].max())) * 1.03
    for c, dataset in enumerate(DATASETS, start=1):
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", showlegend=False,
                                 line=dict(color="grey", width=0.5, dash="dash")), row=1, col=c)
        for s in [SUBSET, PREDICTED]:
            d = merged[(merged["dataset"] == dataset) & (merged["series"] == s)]
            fig.add_trace(go.Scatter(x=d["published"], y=d["scaled"], mode="markers", name=label(s),
                                     legendgroup=s, showlegend=c == 1,
                                     marker=dict(color=color(s, 0.6), size=2.5)), row=1, col=c)
        fig.update_xaxes(range=[0, top], nticks=4, tickangle=90, row=1, col=c)
        fig.update_yaxes(range=[0, top], nticks=4, showticklabels=c == 1, row=1, col=c)
    fig.update_yaxes(title="Subset cells per well (x 9/4)", row=1, col=1)
    fig.update_layout(title=title, margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(24)))
    fig.add_annotation(text="Published cells per well (same well)", x=0.5, xref="paper",
                       y=-ns.mm(11) / ns.mm(40), yref="paper", showarrow=False, yanchor="top")
    ns.legend_below(fig, below_mm=15, height_mm=70)
    return ns.apply(fig)


def umap_panels(fitted: pd.DataFrame, placed: dict[str, pd.DataFrame], title: str):
    """Fig 3E: map fitted on Original (full); each subset placed in it over grey full points."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    keys = [FULL] + list(placed)
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[label(k) for k in keys],
                        shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.02)
    for c, key in enumerate(keys, start=1):
        if key != FULL:
            fig.add_trace(go.Scattergl(x=fitted["Axis 1"], y=fitted["Axis 2"], mode="markers", showlegend=False,
                                       hoverinfo="skip", marker=dict(color="rgb(215,215,215)", size=1.5)),
                          row=1, col=c)
        data = fitted if key == FULL else placed[key]
        for site in HEPG2_SITES:
            d = data[data["Metadata_Partner"] == site]
            fig.add_trace(go.Scattergl(x=d["Axis 1"], y=d["Axis 2"], mode="markers", name=site, legendgroup=site,
                                       showlegend=c == 1, hovertext=d["Metadata_EOS"],
                                       marker=dict(color=SITE_COLORS[site], size=1.5 if key == FULL else 3.5,
                                                   opacity=0.6 if key == FULL else 0.9)), row=1, col=c)
        fig.update_xaxes(title="UMAP Axis 1", row=1, col=c)
    fig.update_yaxes(title="UMAP Axis 2", row=1, col=1)
    for k, ann in enumerate(fig.layout.annotations):  # panel titles in the series colour
        ann.font = dict(color=color(keys[k]))
    fig.update_layout(title=title, margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(22)),
                      legend_itemsizing="constant")
    ns.legend_below(fig, below_mm=14, height_mm=72)
    fig = ns.apply(fig)
    for k, ann in enumerate(fig.layout.annotations):
        if k < len(keys):
            ann.font.color = color(keys[k])
    return fig


def umap_same_compounds(points: pd.DataFrame, background: pd.DataFrame, title: str):
    """One panel per HepG2 site: the B1001 compounds in the full-data map, coloured by series."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=4, subplot_titles=HEPG2_SITES, shared_xaxes=True, shared_yaxes=True,
                        horizontal_spacing=0.02)
    for c, site in enumerate(HEPG2_SITES, start=1):
        bg = background[background["Metadata_Partner"] == site]
        fig.add_trace(go.Scattergl(x=bg["Axis 1"], y=bg["Axis 2"], mode="markers", showlegend=False,
                                   hoverinfo="skip", marker=dict(color="rgb(225,225,225)", size=1.5)), row=1, col=c)
        for s in [FULL_B1001, SUBSET, PREDICTED]:
            d = points[(points["Metadata_Partner"] == site) & (points["series"] == s)]
            fig.add_trace(go.Scattergl(x=d["Axis 1"], y=d["Axis 2"], mode="markers", name=label(s), legendgroup=s,
                                       showlegend=c == 1, hovertext=d["Metadata_EOS"],
                                       marker=dict(color=color(s, 0.85), size=3.5,
                                                   symbol="circle-open" if s == FULL_B1001 else "circle",
                                                   line=dict(width=0.75))), row=1, col=c)
        fig.update_xaxes(title="UMAP Axis 1", row=1, col=c)
    fig.update_yaxes(title="UMAP Axis 2", row=1, col=1)
    fig.update_layout(title=title, margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(22)),
                      legend_itemsizing="constant")
    ns.legend_below(fig, below_mm=14, height_mm=72)
    return ns.apply(fig)


def distribution_panels(results: dict, metric: str, title: str, x_title: str, series=SERIES, n_cols=None):
    """UTIL.distribution_plot, one panel per series. results: series -> row with signal, null,
    percent, value_95."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    keys = [s for s in series if s in results]
    n_cols = n_cols or len(keys)
    titles = [f"{label(s)}<br>{metric} = {results[s]['percent']}" for s in keys]
    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=titles, shared_yaxes=False, horizontal_spacing=0.05)
    bins = np.linspace(-1, 1, 41)
    for c, s in enumerate(keys, start=1):
        r = results[s]
        for kind, values, opacity in [("null", r["null"], 0.35), ("signal", r["signal"], 0.8)]:
            v = np.asarray(values, dtype=float)
            v = v[~np.isnan(v)]
            counts, edges = np.histogram(v, bins=bins, density=True)
            fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=edges[1] - edges[0],
                                 name="null (random pairs)" if kind == "null" else "signal",
                                 legendgroup=kind, showlegend=c == 1,
                                 marker=dict(color="rgb(150,150,150)" if kind == "null" else color(s, 0.75),
                                             line=dict(width=0))), row=1, col=c)
        fig.add_vline(x=r["value_95"], line=dict(color="black", width=ns.LINE_PT, dash="dash"), row=1, col=c)
        fig.update_xaxes(title=x_title if c == (n_cols + 1) // 2 else None, range=[-1, 1], nticks=5, row=1, col=c)
    fig.update_yaxes(title="Density", row=1, col=1)
    fig.update_layout(barmode="overlay", bargap=0, title=title,
                      margin=dict(l=ns.mm(10), r=ns.mm(2), t=ns.mm(14), b=ns.mm(18)))
    ns.legend_below(fig, below_mm=11, height_mm=60)
    return ns.apply(fig)


def control_heatmaps(mats: dict, title: str):
    """The authors' control correlation on plate B1001, one heat map per series."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    keys = list(mats)
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[label(k) for k in keys], horizontal_spacing=0.06)
    for c, k in enumerate(keys, start=1):
        m = mats[k]
        fig.add_trace(go.Heatmap(z=m.values, x=list(m.columns), y=list(m.index), zmin=-1, zmax=1,
                                 colorscale="RdBu_r", showscale=c == len(keys),
                                 colorbar=dict(thickness=6, len=0.9, tickfont=dict(ns.FONT)),
                                 text=np.round(m.values, 2), texttemplate="%{text}",
                                 textfont=dict(size=4)), row=1, col=c)
        fig.update_yaxes(autorange="reversed", showticklabels=c == 1, row=1, col=c)
        fig.update_xaxes(tickangle=90, row=1, col=c)
    fig.update_layout(title=title, margin=dict(l=ns.mm(22), r=ns.mm(2), t=ns.mm(10), b=ns.mm(24)))
    fig = ns.apply(fig)
    fig.update_traces(textfont_size=4, selector=dict(type="heatmap"))
    return fig


def percent_figure(table: pd.DataFrame, title: str, y_title: str, series=SERIES):
    """Percent per series and comparison, seed range as error bar. Columns: x, series, percent, min, max."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for s in series:
        d = table[table["series"] == s]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["x"], y=d["percent"], mode="markers", name=label(s), offsetgroup=s,
            marker=dict(color=color(s), size=4, symbol="circle-open" if s == FULL_B1001 else "circle",
                        line=dict(width=0.75, color=color(s))),
            error_y=dict(type="data", symmetric=False, array=d["max"] - d["percent"],
                         arrayminus=d["percent"] - d["min"], thickness=ns.LINE_PT, width=1.5, color=color(s))))
    fig.update_layout(scattermode="group", title=title,
                      margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(8), b=ns.mm(26)))
    fig.update_yaxes(title=y_title, range=[0, 105])
    fig.update_xaxes(tickangle=0)
    ns.legend_below(fig, below_mm=12, height_mm=70)
    return ns.apply(fig)


def check_seed0(spread: pd.DataFrame, fixed: dict) -> None:
    """Print whether the seed-0 values of the fast spread equal the authors' own seed-0 run."""
    s0 = spread[spread["seed"] == 0].set_index("key")["percent"]
    diff = max(abs(float(s0[k]) - float(v)) for k, v in fixed.items())
    print(f"seed-0 check: fast null sampler vs the authors' function, largest difference "
          f"{diff:.2f} percentage points over {len(fixed)} values (0 = identical; the authors print 1 decimal)")
