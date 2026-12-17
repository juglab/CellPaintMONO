"""cpg0029 three-way helpers: inputs, results and figures for the *_3way notebooks.

The analysis is the authors' (utils.py), called unchanged. Inputs keep the authors' file names
because their copairs function writes its results next to its inputs.
"""

from __future__ import annotations

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cellpaintmono.plotting import figure_style as ns  # noqa: E402
from cellpaintmono.plotting.three_way import SERIES_ORDER, color, label  # noqa: E402
from cellpaintmono.profiling.compare_selection import compare  # noqa: E402

DOWN = Path("/project/cell_paint_mono/downstream_reproduction/cpg0029")
FULL_INPUTS = DOWN / "original_full" / "UpdatedCopairsVersion"
PROFILES = DOWN / "profiles" / "profiling"
THREE_WAY = DOWN / "three_way"

PLATES = {  # plate -> (batch, dye set)
    "BR00122250": ("2023_05_15_Batch1", "Standard CP"),
    "BR00122246": ("2023_05_15_Batch1", "CP + MitoBrilliant"),
    "BR00122247": ("2023_05_17_Batch2", "CP + Phenovue phalloidin 400LS"),
    "BR00122248": ("2023_05_17_Batch3", "Standard CP (exposed to ChromaLive)"),
    "BR00122249": ("2023_08_02_Batch5", "ChromaLive + Hoechst"),
}
DYE_ORDER = [label_ for _, label_ in PLATES.values()]
PHASE_PLATE = "BR00122249"
CHANNELS = ["DNA", "ER", "RNA", "AGP", "Mito", "Brightfield", "Phase"]
FIELDS = {"full": 9, "subset": 4}  # fields of view per well


# Subsets' feature list: "published_features" (main notebooks) or "own_features" (*_own_features).
VARIANT = "own_features"
VARIANT_DIRS = {"own_features": "UpdatedCopairsVersion", "published_features": "published_features"}
NO_IQ = "published_features_no_image_quality"  # extra result without Image_ImageQuality features (D-29-4)
VARIANT_DIRS[NO_IQ] = NO_IQ


def set_variant(variant: str):
    global VARIANT
    if variant not in VARIANT_DIRS:
        raise ValueError(variant)
    VARIANT = variant


def series_dir(series: str, variant: str | None = None) -> Path:
    variant = variant or VARIANT
    if series == "original_full" and variant != NO_IQ:
        return THREE_WAY / series / "UpdatedCopairsVersion"
    return THREE_WAY / series / VARIANT_DIRS[variant]


def fs_name(plate: str) -> str:
    """The authors' name of the profile file each figure reads (phase rule for BR00122249)."""
    if plate == PHASE_PLATE:
        return f"{plate}_normalized_feature_select_negcon_batch_wo_phasefeatures.csv"
    return f"{plate}_normalized_feature_select_negcon_batch.csv"


def input_dict(series: str, variant: str | None = None) -> dict[str, str]:
    """{file: dye set} in the authors' order, as their notebooks build it."""
    return {str(series_dir(series, variant) / fs_name(p)): name for p, (_, name) in PLATES.items()}


def copy_plain(source: Path, target: Path):
    """Copy a profile as plain CSV (the authors' cell-count function cannot read gzip)."""
    with open(source, "rb") as handle:
        is_gzip = handle.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gzip else open
    with opener(source, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)


def prepare_inputs(phase_rule) -> pd.DataFrame:
    """Own-features inputs under the authors' names. BR00122249 gets the authors' phase rule and
    is saved with its index, as Analysis_redo.ipynb cell 14 does."""
    rows = []
    for series in SERIES_ORDER:
        out = series_dir(series, "own_features")
        out.mkdir(parents=True, exist_ok=True)
        for plate, (batch, _) in PLATES.items():
            target = out / fs_name(plate)
            if series == "original_full":
                source = FULL_INPUTS / fs_name(plate)
                copy_plain(source, target)
            elif plate == PHASE_PLATE:
                source = PROFILES / series / batch / plate / f"{plate}_normalized_negcon.csv.gz"
                phase_rule(file=str(source)).to_csv(target)
            else:
                source = PROFILES / series / batch / f"{plate}_normalized_feature_select_negcon_batch.csv.gz"
                copy_plain(source, target)
            rows.append({"series": series, "plate": plate, "file": target.name, "from": str(source)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ feature selection check


def kept(series: str, plate: str) -> list[str]:
    cols = pd.read_csv(series_dir(series) / fs_name(plate), nrows=0).columns
    return [c for c in cols if not c.startswith("Metadata_") and c != "Unnamed: 0"]


def measurable(plate: str) -> list[str]:
    """Features both subset series measure before selection (normalized_negcon columns)."""
    batch = PLATES[plate][0]
    sets = []
    for series in ["original_subset", "microsplit_predicted_subset"]:
        cols = pd.read_csv(PROFILES / series / batch / plate / f"{plate}_normalized_negcon.csv.gz", nrows=0).columns
        sets.append({c for c in cols if not c.startswith("Metadata_")})
    feats = set.intersection(*sets)
    if plate == PHASE_PLATE:
        feats = {f for f in feats if "Phase" not in f}
    return sorted(feats)


def dropped(series: str, plate: str) -> pd.DataFrame | None:
    """Which rule removed each feature (PROFILING's *_dropped.csv; batch level)."""
    if plate == PHASE_PLATE:
        return None  # selected again per plate by the phase rule; see phase_rule_dropped
    batch = PLATES[plate][0]
    path = PROFILES / series / batch / f"{batch}_feature_select_negcon_batch_dropped.csv"
    return pd.read_csv(path) if path.exists() else None


def feature_selection_tables(plate: str, extra_dropped: dict | None = None):
    """Counts and per-feature table for one plate (see cellpaintmono.profiling.compare_selection)."""
    kept_lists = {s: kept(s, plate) for s in SERIES_ORDER}
    drops = {s: d for s in ["original_subset", "microsplit_predicted_subset"] if (d := dropped(s, plate)) is not None}
    drops.update(extra_dropped or {})
    return compare(kept_lists, measurable=measurable(plate), dropped=drops, channels=CHANNELS)


# ------------------------------------------------------------------ results


def read_results(series: str, filename: str, variant: str | None = None) -> pd.DataFrame:
    """Aggregate (per compound) copairs results of all plates of a series, long format."""
    frames = []
    for plate, (_, name) in PLATES.items():
        stem = (series_dir(series, variant) / fs_name(plate)).as_posix()[:-4]
        agg = pd.read_csv(f"{stem}_Aggregate_result_NegconNorm_mAP_{filename}.csv")
        frames.append(agg.assign(dataset=name, plate=plate, series=series))
    return pd.concat(frames, ignore_index=True)


def compounds_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the DMSO group row ("control") of a copairs aggregate table: every "% retrieved" and
    median in the three-way tables counts compounds only, out of 90 or 30 (deviation D-29-1)."""
    return df[df["Metadata_broad_sample"] != "control"]


def subset_compounds() -> set[str]:
    """Compounds present in the subsets (30 of the 90, plus the DMSO control group)."""
    df = pd.read_csv(series_dir("original_subset") / fs_name("BR00122250"), usecols=["Metadata_broad_sample"])
    return set(df["Metadata_broad_sample"].fillna("control"))


def cell_counts(series: str, scaled: bool = False) -> pd.DataFrame:
    """Mean cells per well per compound and dye set; scaled=True multiplies the subsets by 9/4."""
    frames = []
    for plate, (_, name) in PLATES.items():
        df = pd.read_csv(series_dir(series) / fs_name(plate))
        df = df.rename(columns={"Metadata_broad_sample.1": "Metadata_BRD ID"})
        counts = df.groupby("Metadata_BRD ID")["Metadata_Count_Cells"].mean().rename("cells").reset_index()
        if scaled and series != "original_full":
            counts["cells"] *= FIELDS["full"] / FIELDS["subset"]
        frames.append(counts.assign(dataset=name, series=series))
    return pd.concat(frames, ignore_index=True)


def seed_spread(series: str, filename: str, seeds=range(10), threshold=0.05) -> pd.DataFrame:
    """Fraction retrieved (corrected p < threshold) per dye set for several seeds (the authors use 2)."""
    from copairs.map import mean_average_precision

    rows = []
    for plate, (_, name) in PLATES.items():
        stem = (series_dir(series) / fs_name(plate)).as_posix()[:-4]
        result = pd.read_csv(f"{stem}_Result_NegconNorm_mAP_{filename}.csv", index_col=0)
        for seed in seeds:
            agg = mean_average_precision(result, sameby=["Metadata_broad_sample"], null_size=10000,
                                         threshold=threshold, seed=seed)
            agg = compounds_only(agg)
            rows.append({"series": series, "dataset": name, "seed": seed,
                         "fraction_retrieved": float((agg["corrected_p_value"] < threshold).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures


def violin_figure(results: pd.DataFrame, title: str, x_title: str = "Mean average precision",
                  categories: list[str] | None = None, height_mm: float = 110):
    """Fig 4A / 5A violins, three series per row; categories: rows top to bottom (default: dye sets)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    # added bottom-up so Original (full) is on top within each dye set
    for series in SERIES_ORDER[::-1]:
        d = results[results["series"] == series]
        fig.add_trace(go.Violin(
            x=d["mean_average_precision"], y=d["dataset"], name=label(series), orientation="h",
            line=dict(color=color(series), width=ns.LINE_PT), fillcolor=color(series, 0.35),
            box=dict(visible=True, line=dict(width=ns.LINE_PT)), points="all", pointpos=0, jitter=0.6,
            marker=dict(size=1.6, color=color(series)), spanmode="hard", scalemode="width",
            offsetgroup=series, alignmentgroup="dye_sets",
        ))
    fig.update_layout(violinmode="group", violingap=0.25, violingroupgap=0.05, title=title,
                      margin=dict(l=ns.mm(38), r=ns.mm(2), t=ns.mm(6), b=ns.mm(16)))
    fig.update_xaxes(title=x_title, range=[0, 1.02])
    fig.update_yaxes(categoryorder="array", categoryarray=(categories or DYE_ORDER)[::-1])
    ns.legend_below(fig, below_mm=9, height_mm=height_mm)
    fig = ns.apply(fig)
    fig.update_layout(violinmode="group", violingap=0.12, violingroupgap=0.0, legend_traceorder="reversed")
    return fig


def per_compound_figure(results: pd.DataFrame, counts: pd.DataFrame, moa: pd.DataFrame, title: str,
                        size_note: str):
    """Fig 4B / 5B: mAP per compound by MoA, marker area = mean cells per well; subsets' compounds."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    def brd(s):
        parts = str(s).split("-")
        return parts[1] if len(parts) > 1 else None

    df = results.assign(**{"BRD ID": results["Metadata_broad_sample"].map(brd)})
    df = df.merge(moa, on="BRD ID").merge(counts.rename(columns={"Metadata_BRD ID": "BRD ID"}),
                                          on=["BRD ID", "dataset", "series"], how="left")
    keep = set(df.loc[df["series"] == "original_subset", "BRD ID"])
    df = df[df["BRD ID"].isin(keep)]
    order = (df[df["series"] == "original_full"].groupby("MoA")["mean_average_precision"].mean()
             .sort_values().index.tolist())
    fig = make_subplots(rows=len(DYE_ORDER), cols=1, shared_xaxes=True, vertical_spacing=0.045,
                        subplot_titles=DYE_ORDER)
    max_cells = df["cells"].max()
    for r, dye in enumerate(DYE_ORDER, start=1):
        for k, series in enumerate(SERIES_ORDER):
            d = df[(df["dataset"] == dye) & (df["series"] == series)]
            fig.add_trace(go.Scatter(
                x=d["MoA"], y=d["mean_average_precision"], mode="markers", name=label(series),
                legendgroup=series, showlegend=r == 1, hovertext=d["Common Name"],
                marker=dict(color=color(series, 0.75), size=d["cells"], sizemode="area",
                            sizeref=2.0 * max_cells / (7.0 ** 2), sizemin=1.5,
                            line=dict(width=0.3, color=color(series))),
                offsetgroup=str(k),
            ), row=r, col=1)
        fig.update_yaxes(title="mAP" if r == 3 else None, range=[-0.05, 1.05], row=r, col=1)
    fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=90)
    fig.update_layout(title=f"{title}<br><span style='font-weight:normal'>{size_note}</span>",
                      scattermode="group", margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(15), b=ns.mm(62)))
    ns.legend_below(fig, below_mm=55, height_mm=225)
    fig = ns.apply(fig)
    fig.update_layout(legend_itemsizing="constant", violinmode="group")
    return fig


def retrieved_table(spread: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    """Fraction retrieved: the authors' seed (2) and the min-max over seeds 0-9, per series and dye set."""
    rng = spread.groupby(["dataset", "series"])["fraction_retrieved"].agg(["min", "max"])
    fixed = compounds_only(fixed)
    fix = fixed.groupby(["dataset", "series"]).apply(lambda d: (d["corrected_p_value"] < 0.05).mean(),
                                                     include_groups=False).rename("seed_2")
    table = pd.concat([fix, rng], axis=1).reset_index()
    table["series"] = table["series"].map(label)
    table["dataset"] = pd.Categorical(table["dataset"], DYE_ORDER, ordered=True)
    return (table.sort_values(["dataset", "series"])
            .assign(**{c: lambda t, c=c: (100 * t[c]).round(1) for c in ["seed_2", "min", "max"]})
            .rename(columns={"seed_2": "% retrieved (seed 2)", "min": "min % (seeds 0-9)",
                             "max": "max % (seeds 0-9)"}))


def distribution_figure(counts_by_version: dict[str, pd.DataFrame], title: str):
    """Mean cells per well per compound, three series, as measured and scaled to a whole well."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(counts_by_version), subplot_titles=list(counts_by_version),
                        horizontal_spacing=0.1)
    for c, (_, counts) in enumerate(counts_by_version.items(), start=1):
        for series in SERIES_ORDER:
            d = counts[counts["series"] == series]
            fig.add_trace(go.Box(y=d["cells"], x=d["dataset"], name=label(series), legendgroup=series,
                                 showlegend=c == 1, marker=dict(color=color(series), size=1.5),
                                 line=dict(color=color(series), width=ns.LINE_PT),
                                 fillcolor=color(series, 0.3), boxpoints="all", jitter=0.5, pointpos=0),
                          row=1, col=c)
        fig.update_yaxes(title="Mean cells per well" if c == 1 else None, row=1, col=c)
    fig.update_layout(boxmode="group", title=title, margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(8), b=ns.mm(40)))
    fig.update_xaxes(tickangle=45, categoryorder="array", categoryarray=DYE_ORDER)
    ns.legend_below(fig, below_mm=33, height_mm=100)
    return ns.apply(fig)


def same_compounds_table(results: pd.DataFrame) -> pd.DataFrame:
    """Median mAP and % of compounds with corrected p < 0.05, Original (full) restricted to the
    subsets' compounds (its p values stay those of the authors' run over all 90 compounds)."""
    same = compounds_only(results[(results["series"] != "original_full")
                                  | results["Metadata_broad_sample"].isin(subset_compounds())])
    med = same.pivot_table(index="dataset", columns="series", values="mean_average_precision", aggfunc="median")
    ret = same.assign(ok=same["corrected_p_value"] < 0.05).pivot_table(
        index="dataset", columns="series", values="ok", aggfunc="mean") * 100
    table = pd.concat({"median mAP": med[SERIES_ORDER].round(2), "% p < 0.05": ret[SERIES_ORDER].round(0)}, axis=1)
    table.columns = pd.MultiIndex.from_tuples([(a, label(b)) for a, b in table.columns])
    return table.reindex(DYE_ORDER)


# ================================================================== Fig 8, Supp Figs 2-4, 7, 9, Supp Table 2

SHORT = {  # short dye-set names for small panels
    "Standard CP": "Standard CP",
    "CP + MitoBrilliant": "CP + MitoBrilliant",
    "CP + Phenovue phalloidin 400LS": "CP + Phalloidin 400LS",
    "Standard CP (exposed to ChromaLive)": "Standard CP after ChromaLive",
    "ChromaLive + Hoechst": "ChromaLive + Hoechst",
}
TINY = {  # tick labels of the per-MoA panels
    "Standard CP": "CP",
    "CP + MitoBrilliant": "CP+Mito",
    "CP + Phenovue phalloidin 400LS": "CP+Phal",
    "Standard CP (exposed to ChromaLive)": "CP after CL",
    "ChromaLive + Hoechst": "CL+Hoe",
}
TINY_NOTE = ("CP = Standard CP; CP+Mito = CP + MitoBrilliant; CP+Phal = CP + Phenovue phalloidin 400LS; "
             "CP after CL = Standard CP exposed to ChromaLive; CL+Hoe = ChromaLive + Hoechst")
N_COMPOUNDS = {"original_full": 90, "original_subset": 30, "microsplit_predicted_subset": 30}
MOA_FILE = "/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis/copairs_csv/LC00009948_MoA_Common_Names.csv"
PUBLISHED = Path("/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis")


def result_dicts(series: str, filename: str, variant: str | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """({Result csv: dye set}, {Aggregate csv: dye set}) as the authors' notebooks build them."""
    res, agg = {}, {}
    for plate, (_, name) in PLATES.items():
        stem = (series_dir(series, variant) / fs_name(plate)).as_posix()[:-4]
        res[f"{stem}_Result_NegconNorm_mAP_{filename}.csv"] = name
        agg[f"{stem}_Aggregate_result_NegconNorm_mAP_{filename}.csv"] = name
    return res, agg


def restrict_to_subset(df: pd.DataFrame, col: str = "Metadata_broad_sample") -> pd.DataFrame:
    return df[df[col].isin(subset_compounds())]


# ------------------------------------------------------------------ Fig 8 / Supp Fig 7


def r2_table(frames: dict[str, pd.DataFrame], pairs, trendline_fn) -> pd.DataFrame:
    """r² of the authors' OLS trend line (their scatter_plot_comparison_colorblack_trendline,
    read back with plotly's get_trendline_results) per dye-set pair and series; plus Original
    (full) restricted to the subsets' 30 compounds."""
    import plotly.express as px

    def r2(df, a, b):
        fig = trendline_fn(df.copy(), col1=a, col2=b)
        return float(px.get_trendline_results(fig).px_fit_results.iloc[0].rsquared)

    rows = []
    for a, b in pairs:
        row = {"comparison": f"{a} vs {b}"}
        for series in SERIES_ORDER:
            row[label(series)] = r2(frames[series], a, b)
        row["Original (full), same 30 compounds"] = r2(restrict_to_subset(frames["original_full"]), a, b)
        row["n compounds (full / subsets)"] = f"{len(frames['original_full'])} / {len(frames['original_subset'])}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("comparison").round(3)


def big_differences(frames: dict[str, pd.DataFrame], pairs, cutoff=0.3) -> pd.DataFrame:
    """Compounds whose mAP differs by at least `cutoff` between the two dye sets (the authors
    colour these by MoA; 0.3 is the cutoff hard-coded in their trend-line plot)."""
    rows = []
    for a, b in pairs:
        for series in SERIES_ORDER:
            df = frames[series]
            big = df[(df[a] - df[b]).abs() >= cutoff]
            rows.append({"comparison": f"{a} vs {b}", "series": label(series),
                         "n compounds": len(df), f"n with |difference| >= {cutoff}": len(big),
                         "their MoAs": "; ".join(sorted(big["MoA"].astype(str)))})
    return pd.DataFrame(rows)


def dye_comparison_figure(rows: list[dict], title: str, cutoff: float = 0.3):
    """Fig 8 / Supp Fig 7: dye set a (x) against b (y) per compound, one column per series; compounds
    differing by >= cutoff are filled. rows: dicts with frames, a, b, metric, r2."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    titles = [label(s) if r == 0 else "" for r in range(len(rows)) for s in SERIES_ORDER]
    fig = make_subplots(rows=len(rows), cols=3, subplot_titles=titles, horizontal_spacing=0.07,
                        vertical_spacing=0.09 if len(rows) > 2 else 0.16)
    for r, spec in enumerate(rows, start=1):
        a, b = spec["a"], spec["b"]
        for c, series in enumerate(SERIES_ORDER, start=1):
            df = spec["frames"][series]
            big = (df[a] - df[b]).abs() >= cutoff
            for flag, name, sym in [(False, f"|difference| < {cutoff}", "circle-open"),
                                    (True, f"|difference| ≥ {cutoff}", "circle")]:
                d = df[big == flag]
                fig.add_trace(go.Scatter(
                    x=d[a], y=d[b], mode="markers", hovertext=d["MoA"] + " | " + d["Common Name"].astype(str),
                    name=label(series), legendgroup=series, showlegend=r == 1 and flag,
                    marker=dict(symbol=sym, size=3.2, color=color(series, 0.9 if flag else 0.55),
                                line=dict(width=0.5, color=color(series)))), row=r, col=c)
            slope, intercept = np.polyfit(df[a], df[b], 1)
            fig.add_trace(go.Scatter(x=[0, 1], y=[intercept, intercept + slope], mode="lines",
                                     line=dict(color=color(series), width=ns.LINE_PT), showlegend=False,
                                     hoverinfo="skip"), row=r, col=c)
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color="rgb(150,150,150)", width=0.5, dash="dash")), row=r, col=c)
            fig.add_annotation(text=f"r² = {spec['r2'][label(series)]:.3f}", x=1.0, y=1.0,
                               xref="x domain", yref="y domain", xanchor="right", yanchor="bottom",
                               showarrow=False, row=r, col=c)
            fig.update_xaxes(range=[-0.03, 1.03], tickvals=[0, 0.5, 1], title=f"{SHORT[a]}", row=r, col=c)
            fig.update_yaxes(range=[-0.03, 1.03], tickvals=[0, 0.5, 1], row=r, col=c,
                             title=f"{spec['metric']} mAP<br>{SHORT[b]}" if c == 1 else None)
    for name, sym in [(f"|difference| < {cutoff}", "circle-open"), (f"|difference| ≥ {cutoff}", "circle")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, showlegend=True,
                                 marker=dict(symbol=sym, size=3.2, color="rgb(110,110,110)")), row=1, col=1)
    height = 55 * len(rows) + 30
    fig.update_layout(title=title, margin=dict(l=ns.mm(16), r=ns.mm(2), t=ns.mm(9), b=ns.mm(24)))
    ns.legend_below(fig, below_mm=12, height_mm=height)
    fig = ns.apply(fig)
    fig.update_layout(width=ns.mm(180), height=ns.mm(height))
    return fig


# ------------------------------------------------------------------ Supp Fig 2 / 4


def moa_long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table (series, MoA, compound, dye set, mAP), subsets' compounds only."""
    keep = set(frames["original_subset"]["Metadata_broad_sample"])
    rows = []
    for series in SERIES_ORDER:
        df = frames[series][frames[series]["Metadata_broad_sample"].isin(keep)]
        long = df.melt(id_vars=["Metadata_broad_sample", "MoA", "Common Name"], value_vars=DYE_ORDER,
                       var_name="dataset", value_name="mAP")
        rows.append(long.assign(series=series))
    return pd.concat(rows, ignore_index=True)


def moa_panels_figure(long: pd.DataFrame, title: str, ncols: int = 5):
    """Supp Fig 2 / 4 layout: one panel per MoA, mAP of each of its compounds per dye set; the three
    series side by side at each dye set; first compound of a MoA = circle, second = diamond."""
    import textwrap

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    moas = sorted(long["MoA"].unique(), key=str.lower)
    nrows = -(-len(moas) // ncols)
    titles = ["<br>".join(textwrap.wrap(m, 28)) for m in moas]
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, shared_xaxes=True, shared_yaxes=True,
                        horizontal_spacing=0.015, vertical_spacing=0.062)
    offset = {s: o for s, o in zip(SERIES_ORDER, (-0.25, 0.0, 0.25))}
    xpos = {d: i for i, d in enumerate(DYE_ORDER)}
    symbols = ["circle", "diamond", "square"]
    legend_done = set()
    for k, moa in enumerate(moas):
        r, c = divmod(k, ncols)
        d_moa = long[long["MoA"] == moa]
        compounds = sorted(d_moa["Metadata_broad_sample"].unique())
        for j, cpd in enumerate(compounds):
            for series in SERIES_ORDER:
                d = d_moa[(d_moa["Metadata_broad_sample"] == cpd) & (d_moa["series"] == series)]
                key = (series, j)
                fig.add_trace(go.Scatter(
                    x=d["dataset"].map(xpos) + offset[series], y=d["mAP"], mode="markers",
                    name=label(series), legendgroup=series, showlegend=j == 0 and key not in legend_done,
                    hovertext=d["Common Name"].astype(str) + " | " + d["dataset"],
                    marker=dict(symbol=symbols[j], size=3.0, color=color(series, 0.85),
                                line=dict(width=0.3, color=color(series)))), row=r + 1, col=c + 1)
                legend_done.add(key)
    for j, name in enumerate(["first compound of the MoA", "second compound"]):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, showlegend=True,
                                 marker=dict(symbol=symbols[j], size=3.0, color="rgb(110,110,110)")), row=1, col=1)
    fig.update_xaxes(tickmode="array", tickvals=list(range(5)), ticktext=[TINY[d] for d in DYE_ORDER],
                     tickangle=90, range=[-0.6, 4.6])
    fig.update_yaxes(range=[-0.05, 1.1], tickvals=[0, 0.5, 1])
    for c in range(1, ncols + 1):  # tick labels under the lowest panel of each column
        last = max(r for r in range(1, nrows + 1) if (r - 1) * ncols + c <= len(moas))
        fig.update_xaxes(showticklabels=True, row=last, col=c)
    fig.update_yaxes(title="mAP", col=1)
    # dye-set abbreviations: TINY_NOTE, printed under the figure by the notebook
    fig.update_layout(title=title, margin=dict(l=ns.mm(10), r=ns.mm(2), t=ns.mm(14), b=ns.mm(22)))
    ns.legend_below(fig, below_mm=16, height_mm=225)
    fig = ns.apply(fig)
    fig.update_annotations(font_size=6)  # MoA titles: 6 pt so two lines fit a 34 mm panel
    fig.update_layout(width=ns.mm(180), height=ns.mm(225))
    return fig


def moa_agreement(long: pd.DataFrame) -> pd.DataFrame:
    """Per dye set: how far each subset's per-compound mAP is from Original (full) (same compounds)."""
    wide = long.pivot_table(index=["dataset", "Metadata_broad_sample"], columns="series", values="mAP")
    rows = []
    for dye in DYE_ORDER:
        w = wide.loc[dye]
        row = {"dye set": dye}
        for a, b in [("original_full", "original_subset"), ("original_full", "microsplit_predicted_subset"),
                     ("original_subset", "microsplit_predicted_subset")]:
            diff = (w[a] - w[b]).abs()
            row[f"{label(a)} vs {label(b)}: median |diff|"] = round(float(diff.median()), 2)
            row[f"{label(a)} vs {label(b)}: n |diff| >= 0.3"] = int((diff >= 0.3).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("dye set")


# ------------------------------------------------------------------ Supp Fig 3


def threshold_spread(series: str, filename: str, thresholds, seeds=range(10)) -> pd.DataFrame:
    """% of compounds with corrected p below each threshold, for seeds 0-9 (same per-compound AP,
    new random null), divided by the series' own compound count (90 or 30)."""
    from copairs.map import mean_average_precision

    rows = []
    for plate, (_, name) in PLATES.items():
        stem = (series_dir(series) / fs_name(plate)).as_posix()[:-4]
        result = pd.read_csv(f"{stem}_Result_NegconNorm_mAP_{filename}.csv", index_col=0)
        for seed in seeds:
            agg = compounds_only(mean_average_precision(result, sameby=["Metadata_broad_sample"], null_size=10000,
                                                        threshold=0.05, seed=seed))
            for t in thresholds:
                rows.append({"series": series, "dataset": name, "seed": seed, "threshold": t,
                             "percent": 100 * float((agg["corrected_p_value"] < t).sum()) / N_COMPOUNDS[series]})
    return pd.DataFrame(rows)


def same30_fraction(filename: str, thresholds) -> pd.DataFrame:
    """Original (full) counted over the subsets' 30 compounds only (not the DMSO group): % of the 30
    with corrected p below each threshold; p values from the authors' run over all 90."""
    rows = []
    for path, name in result_dicts("original_full", filename)[1].items():
        agg = compounds_only(restrict_to_subset(pd.read_csv(path)))
        for t in thresholds:
            rows.append({"dataset": name, "threshold": t,
                         "percent": 100 * float((agg["corrected_p_value"] < t).sum()) / N_COMPOUNDS["original_subset"]})
    return pd.DataFrame(rows)


def threshold_table(series: str, filename: str, thresholds) -> pd.DataFrame:
    """Seed-2 results (the authors' run): % of the series' compounds (90 or 30; the DMSO group row is
    not counted) with corrected p below each threshold. Rows = threshold, columns = dye set, as the
    authors' different_threshold_metric returns them (deviation D-29-1)."""
    out = {}
    for path, name in result_dicts(series, filename)[1].items():
        agg = compounds_only(pd.read_csv(path))
        out[name] = {t: 100 * float((agg["corrected_p_value"] < t).sum()) / N_COMPOUNDS[series] for t in thresholds}
    return pd.DataFrame(out)[DYE_ORDER]


def published_threshold_long(filename: str, thresholds, different_threshold_metric) -> pd.DataFrame:
    """The authors' different_threshold_metric (÷ 90, every row) on their published aggregate files:
    the values printed in Supp Fig 3 (panel A reproduces exactly; panel B is about 2 points off,
    REPRODUCTION_CHECK.md)."""
    published = {str(PUBLISHED / "copairs_csv" / "UpdatedCopairsVersion"
                     / (fs_name(p)[:-4] + f"_Aggregate_result_NegconNorm_mAP_{filename}.csv")): name
                 for p, (_, name) in PLATES.items()}
    t = different_threshold_metric(published, threshold_value=list(thresholds))
    return t.rename_axis("threshold").reset_index().melt(id_vars="threshold", var_name="dataset", value_name="percent")


def fraction_long(tables: dict[str, pd.DataFrame], spread: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stack the authors' different_threshold_metric tables (threshold x dye set) of each series."""
    rows = []
    for series, t in tables.items():
        long = t.rename_axis("threshold").reset_index().melt(id_vars="threshold", var_name="dataset",
                                                             value_name="percent")
        rows.append(long.assign(series=series))
    out = pd.concat(rows, ignore_index=True)
    if spread is not None:
        rng = spread.groupby(["series", "dataset", "threshold"])["percent"].agg(["min", "max"]).reset_index()
        out = out.merge(rng, on=["series", "dataset", "threshold"], how="left")
    return out


def fraction_figure(panels: dict[str, pd.DataFrame], title: str, same30: dict[str, pd.DataFrame] | None = None,
                    published: dict[str, pd.DataFrame] | None = None):
    """Supp Fig 3 layout, split by dye set: % retrieved against the p threshold, one line per series,
    band = range over seeds 0-9; one row per metric. Dotted green: Original (full) counted over the
    subsets' 30 compounds only (its p values from the run over all 90). Dashed black: the published
    values (the authors' files, as printed in the paper)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rows = list(panels)
    fig = make_subplots(rows=len(rows), cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                        vertical_spacing=0.2, subplot_titles=[SHORT[d] for d in DYE_ORDER] + [""] * 5 * (len(rows) - 1))
    for r, metric in enumerate(rows, start=1):
        long = panels[metric]
        for c, dye in enumerate(DYE_ORDER, start=1):
            for series in SERIES_ORDER:
                d = long[(long["dataset"] == dye) & (long["series"] == series)].sort_values("threshold")
                if "min" in d and d["min"].notna().all():
                    fig.add_trace(go.Scatter(x=list(d["threshold"]) + list(d["threshold"])[::-1],
                                             y=list(d["max"]) + list(d["min"])[::-1], fill="toself", mode="lines",
                                             fillcolor=color(series, 0.2), line=dict(width=0), hoverinfo="skip",
                                             showlegend=False), row=r, col=c)
                fig.add_trace(go.Scatter(x=d["threshold"], y=d["percent"], mode="lines+markers", name=label(series),
                                         legendgroup=series, showlegend=r == 1 and c == 1,
                                         line=dict(color=color(series), width=ns.LINE_PT),
                                         marker=dict(size=3, color=color(series))), row=r, col=c)
            if same30 is not None:
                d = same30[metric]
                d = d[d["dataset"] == dye].sort_values("threshold")
                fig.add_trace(go.Scatter(x=d["threshold"], y=d["percent"], mode="lines",
                                         name="Original (full), same 30 compounds", legendgroup="same30",
                                         showlegend=r == 1 and c == 1,
                                         line=dict(color=color("original_full"), width=ns.LINE_PT, dash="dot")),
                              row=r, col=c)
            if published is not None:
                d = published[metric]
                d = d[d["dataset"] == dye].sort_values("threshold")
                fig.add_trace(go.Scatter(x=d["threshold"], y=d["percent"], mode="lines",
                                         name="Original (full), published (paper)", legendgroup="published",
                                         showlegend=r == 1 and c == 1,
                                         line=dict(color="black", width=ns.LINE_PT, dash="dash")),
                              row=r, col=c)
            fig.update_xaxes(type="log", tickvals=[0.001, 0.005, 0.01, 0.05], ticktext=["0.001", "0.005", "0.01", "0.05"],
                             tickangle=90, title="p threshold" if c == 3 else None, row=r, col=c)
        fig.update_yaxes(title=f"{metric}<br>% compounds retrieved", range=[0, 105], row=r, col=1)
    height = 60 * len(rows) + 25
    fig.update_layout(title=title, margin=dict(l=ns.mm(14), r=ns.mm(2), t=ns.mm(9), b=ns.mm(24)))
    ns.legend_below(fig, below_mm=16, height_mm=height)
    fig = ns.apply(fig)
    fig.update_layout(width=ns.mm(180), height=ns.mm(height))
    return fig


# ------------------------------------------------------------------ Supp Table 2


def well_counts(series: str, variant: str | None = None) -> pd.DataFrame:
    """Cells per well (Metadata_Count_Cells) of every plate of a series, long, matched on the well."""
    frames = []
    for plate, (_, name) in PLATES.items():
        df = pd.read_csv(series_dir(series, variant) / fs_name(plate), usecols=["Metadata_Well", "Metadata_Count_Cells",
                                                                         "Metadata_broad_sample"])
        frames.append(df.assign(dataset=name, series=series))
    return pd.concat(frames, ignore_index=True).rename(columns={"Metadata_Count_Cells": "cells"})


def count_summary(counts: pd.DataFrame) -> pd.DataFrame:
    """Min / median / max cells per well per dye set and series: as measured, subsets × 9/4, and
    Original (full) restricted to the subsets' wells."""
    subset_wells = set(counts.loc[counts["series"] == "original_subset", "Metadata_Well"])
    parts = []
    for series in SERIES_ORDER:
        d = counts[counts["series"] == series]
        parts.append(d.assign(version=f"{label(series)}, as measured"))
        if series == "original_full":
            parts.append(d[d["Metadata_Well"].isin(subset_wells)].assign(version="Original (full), subsets' wells"))
        else:
            parts.append(d.assign(cells=d["cells"] * FIELDS["full"] / FIELDS["subset"],
                                  version=f"{label(series)}, × 9/4"))
    long = pd.concat(parts)
    table = long.groupby(["dataset", "version"], sort=False)["cells"].agg(["count", "min", "median", "max"])
    return table.round(0).astype(int).reindex(DYE_ORDER, level=0)


def count_scatter_figure(counts: pd.DataFrame):
    """Cells per well, subset (× 9/4) against Original (full) in the same well, one panel per dye set."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    full = counts[counts["series"] == "original_full"][["dataset", "Metadata_Well", "cells"]]
    fig = make_subplots(rows=1, cols=5, subplot_titles=[SHORT[d] for d in DYE_ORDER], horizontal_spacing=0.035,
                        shared_yaxes=True)
    for c, dye in enumerate(DYE_ORDER, start=1):
        for series in SERIES_ORDER[1:]:
            d = counts[(counts["series"] == series) & (counts["dataset"] == dye)].merge(
                full[full["dataset"] == dye], on=["dataset", "Metadata_Well"], suffixes=("", "_full"))
            fig.add_trace(go.Scatter(x=d["cells_full"], y=d["cells"] * FIELDS["full"] / FIELDS["subset"],
                                     mode="markers", name=label(series), legendgroup=series, showlegend=c == 1,
                                     hovertext=d["Metadata_Well"],
                                     marker=dict(size=2.6, color=color(series, 0.6),
                                                 line=dict(width=0.3, color=color(series)))), row=1, col=c)
        fig.add_trace(go.Scatter(x=[0, 5200], y=[0, 5200], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="rgb(150,150,150)", width=0.5, dash="dash")), row=1, col=c)
        fig.update_xaxes(range=[0, 5200], tickvals=[0, 2500, 5000], title="Original (full)" if c == 3 else None,
                         row=1, col=c)
    fig.update_yaxes(range=[0, 5200], title="Subset × 9/4", col=1)
    fig.update_layout(title="Cells per well: subset (scaled to a whole well) against Original (full), same well",
                      margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(9), b=ns.mm(20)))
    ns.legend_below(fig, below_mm=12, height_mm=62)
    fig = ns.apply(fig)
    fig.update_layout(width=ns.mm(180), height=ns.mm(62))
    return fig


def plate_heatmap_figure(counts: pd.DataFrame, scaled: bool, vmax: float = 5000):
    """Cells per well on the 16 x 24 plate (the authors' heat maps, cividis, 0-5000), one row per dye
    set, one column per series; wells not imaged are blank."""
    import string

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rows_ = list(string.ascii_uppercase[:16])
    titles = [label(s) for s in SERIES_ORDER] + [""] * 12
    fig = make_subplots(rows=5, cols=3, subplot_titles=titles, horizontal_spacing=0.03, vertical_spacing=0.035)
    for r, dye in enumerate(DYE_ORDER, start=1):
        for c, series in enumerate(SERIES_ORDER, start=1):
            d = counts[(counts["series"] == series) & (counts["dataset"] == dye)]
            factor = FIELDS["full"] / FIELDS["subset"] if (scaled and series != "original_full") else 1.0
            lookup = dict(zip(d["Metadata_Well"], d["cells"] * factor))
            z = [[lookup.get(f"{row}{col:02d}", np.nan) for col in range(1, 25)] for row in rows_]
            fig.add_trace(go.Heatmap(z=z, x=list(range(1, 25)), y=rows_, coloraxis="coloraxis",
                                     xgap=0.3, ygap=0.3, hovertemplate="%{y}%{x:02d}: %{z:.0f}<extra></extra>"),
                          row=r, col=c)
    fig.update_yaxes(autorange="reversed", tickvals=["A", "D", "H", "L", "P"], showline=False, ticks="")
    fig.update_xaxes(tickvals=[1, 6, 12, 18, 24], showline=False, ticks="")
    fig.update_xaxes(showticklabels=False)
    fig.update_xaxes(showticklabels=True, row=5)
    for r, dye in enumerate(DYE_ORDER, start=1):
        fig.update_yaxes(title=SHORT[dye].replace(" after ", "<br>after "),
                         row=r, col=1)
    how = "subsets scaled × 9/4 to a whole well" if scaled else "as measured (subsets: 4 of 9 fields)"
    fig.update_layout(title=f"Cells per well on the plate, {how}",
                      coloraxis=dict(colorscale="cividis", cmin=0, cmax=vmax,
                                     colorbar=dict(title="Cells", orientation="h", y=-0.05, yanchor="top",
                                                   x=0.5, len=0.5, thickness=6)),
                      margin=dict(l=ns.mm(14), r=ns.mm(2), t=ns.mm(12), b=ns.mm(16)))
    fig = ns.apply(fig)
    fig.update_yaxes(showline=False, ticks="")
    fig.update_xaxes(showline=False, ticks="")
    fig.update_layout(width=ns.mm(180), height=ns.mm(170))
    return fig


# ------------------------------------------------------------------ Supp Fig 9


def split_violin_figure(excluding: pd.DataFrame, including: pd.DataFrame, title: str):
    """Supp Fig 9 layout: per dye set, distinctiveness mAP excluding (lower half, solid) and including
    (upper half, light, with points) same-MoA compounds as negatives; one panel per series."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[label(s) for s in SERIES_ORDER])
    for c, series in enumerate(SERIES_ORDER, start=1):
        for df, side, alpha, name, pts in [
                (excluding, "negative", 0.55, "excluding same-MoA compounds", False),
                (including, "positive", 0.15, "including same-MoA compounds", "all")]:
            d = df[df["series"] == series]
            fig.add_trace(go.Violin(
                x=d["mean_average_precision"], y=d["dataset"].map(SHORT), orientation="h", side=side,
                name=f"{label(series)}, {name}", showlegend=False,
                line=dict(color=color(series), width=ns.LINE_PT), fillcolor=color(series, alpha),
                box=dict(visible=True, line=dict(width=0.5)), points=pts, pointpos=0.5 if pts else None,
                jitter=0.3, marker=dict(size=1.5, color=color(series)), spanmode="hard", width=0.9,
                meanline=dict(visible=False)), row=1, col=c)
        fig.update_xaxes(range=[0, 1.02], title="Mean average precision" if c == 2 else None, row=1, col=c)
    for name, alpha in [("lower half, solid: same-MoA compounds left out (as in Fig 5)", 0.55),
                        ("upper half, light, with points: same-MoA compounds kept as negatives", 0.15)]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, showlegend=True,
                                 marker=dict(symbol="square", size=7, color=f"rgba(110,110,110,{alpha})",
                                             line=dict(width=0.75, color="rgb(110,110,110)"))), row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=[SHORT[d] for d in DYE_ORDER][::-1])
    fig.update_layout(title=title, violinmode="overlay", margin=dict(l=ns.mm(36), r=ns.mm(2), t=ns.mm(9), b=ns.mm(22)))
    ns.legend_below(fig, below_mm=11, height_mm=85)
    fig = ns.apply(fig)
    fig.update_layout(width=ns.mm(180), height=ns.mm(85))
    return fig


def with_without_table(excluding: pd.DataFrame, including: pd.DataFrame, same_compounds: bool = False) -> pd.DataFrame:
    """Median mAP and % compounds with corrected p < 0.05, excluding vs including same-MoA compounds."""
    parts = []
    for name, df in [("excluding same-MoA", excluding), ("including same-MoA", including)]:
        if same_compounds:
            df = df[(df["series"] != "original_full") | df["Metadata_broad_sample"].isin(subset_compounds())]
        g = compounds_only(df).groupby(["dataset", "series"])
        parts.append(pd.DataFrame({
            ("median mAP", name): g["mean_average_precision"].median().round(2),
            ("% p < 0.05", name): (g["corrected_p_value"].apply(lambda p: (p < 0.05).mean()) * 100).round(0),
        }))
    table = pd.concat(parts, axis=1).sort_index(axis=1, level=0)
    table = table.reset_index()
    table["series"] = pd.Categorical(table["series"].map(label), [label(s) for s in SERIES_ORDER], ordered=True)
    table["dataset"] = pd.Categorical(table["dataset"], DYE_ORDER, ordered=True)
    return table.sort_values(["dataset", "series"]).set_index(["dataset", "series"])


# ================================================================== published feature list


def prepare_published_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subsets' normalized_negcon profiles restricted to the published feature list of each plate.

    A published feature is used only if both subsets measure it and it is finite in every well of
    both (deviation D-29-2, docs/downstream_deviations.md): the two subsets get the same list. A
    feature left out is listed in published_features_dropped.csv with the reason in each series
    ("blank" or "infinite" in this series, or "left out in the other subset").
    Returns (summary, dropped features).
    """
    subsets = ["original_subset", "microsplit_predicted_subset"]
    summary, dropped_all = [], []
    frames, reasons = {}, {}
    for plate, (batch, name) in PLATES.items():
        published = pd.read_csv(series_dir("original_full") / fs_name(plate), nrows=0).columns
        features = [c for c in published if not c.startswith("Metadata_") and c != "Unnamed: 0"]
        for series in subsets:
            df = pd.read_csv(PROFILES / series / batch / plate / f"{plate}_normalized_negcon.csv.gz", low_memory=False)
            frames[(series, plate)] = df
            for f in features:
                if f not in df.columns:
                    reasons[(series, plate, f)] = ("not measured", len(df))
                    continue
                values = pd.to_numeric(df[f], errors="coerce")
                n_blank, n_inf = int(values.isna().sum()), int(np.isinf(values).sum())
                if n_blank:
                    reasons[(series, plate, f)] = ("blank", n_blank)
                elif n_inf:
                    reasons[(series, plate, f)] = ("infinite", n_inf)
        for series in subsets:
            other = [o for o in subsets if o != series][0]
            df = frames[(series, plate)]
            meta = [c for c in df.columns if c.startswith("Metadata_")]
            keep, dropped = [], []
            for f in features:
                own, theirs = reasons.get((series, plate, f)), reasons.get((other, plate, f))
                if own:
                    dropped.append({"plate": plate, "dye set": name, "feature": f, "reason": own[0], "wells": own[1]})
                elif theirs:
                    dropped.append({"plate": plate, "dye set": name, "feature": f,
                                    "reason": "left out in the other subset", "wells": 0})
                else:
                    keep.append(f)
            out = series_dir(series, "published_features")
            out.mkdir(parents=True, exist_ok=True)
            target = out / fs_name(plate)
            if plate == PHASE_PLATE:
                df[meta + keep].to_csv(target)  # with the index, as the authors saved their phase-rule output
            else:
                df[meta + keep].to_csv(target, index=False)
            summary.append({"series": label(series), "plate": plate, "dye set": name, "wells": len(df),
                            "published features": len(features), "used": len(keep),
                            "left out": len(features) - len(keep)})
            dropped_all.append(pd.DataFrame(dropped, columns=["plate", "dye set", "feature", "reason", "wells"])
                               .assign(series=label(series)))
    dropped_all = pd.concat(dropped_all, ignore_index=True)
    for series in subsets:
        (dropped_all[dropped_all["series"] == label(series)].drop(columns="series")
         .to_csv(series_dir(series, "published_features") / "published_features_dropped.csv", index=False))
    return pd.DataFrame(summary), dropped_all


# ------------------------------------------------------------------ without image-quality features
# Extra sensitivity result (deviation D-29-4): the same inputs without the Image_ImageQuality features.


def prepare_no_image_quality_inputs() -> pd.DataFrame:
    """Copy each series' main input (published list) without the Image_ImageQuality_* columns."""
    rows = []
    for series in SERIES_ORDER:
        out = series_dir(series, NO_IQ)
        out.mkdir(parents=True, exist_ok=True)
        for plate, (_, name) in PLATES.items():
            source = series_dir(series, "published_features") / fs_name(plate)
            df = pd.read_csv(source, low_memory=False)
            iq = [c for c in df.columns if c.startswith("Image_ImageQuality_")]
            target = out / fs_name(plate)
            df.drop(columns=iq).to_csv(target, index=False)  # BR00122249 keeps its "Unnamed: 0" column
            rows.append({"series": label(series), "plate": plate, "dye set": name,
                         "features before": sum("Metadata" not in c for c in df.columns),
                         "image-quality features removed": len(iq)})
    return pd.DataFrame(rows)


def no_image_quality_table(filename: str) -> pd.DataFrame:
    """Median mAP and % of compounds retrieved (corrected p < 0.05), main inputs against the inputs
    without image-quality features, per dye set and series (compounds only)."""
    rows = []
    for series in SERIES_ORDER:
        for variant, tag in [("published_features", "with image quality"), (NO_IQ, "without image quality")]:
            d = compounds_only(read_results(series, filename, variant))
            for dye, g in d.groupby("dataset"):
                rows.append({"dataset": dye, "series": label(series), "version": tag,
                             "median mAP": round(float(g["mean_average_precision"].median()), 2),
                             "% retrieved": round(100 * float((g["corrected_p_value"] < 0.05).mean()), 1),
                             "n": len(g)})
    t = pd.DataFrame(rows).pivot(index=["dataset", "series"], columns="version", values=["median mAP", "% retrieved"])
    t = t.reindex(DYE_ORDER, level=0)
    return t.reindex([label(s) for s in SERIES_ORDER], level=1)


def own_vs_published(filename: str, n_by_series: bool = False) -> pd.DataFrame:
    """Median mAP and % p < 0.05 per dye set: Original (full) (all and same 30) and both subset variants.
    n_by_series: % of 90 / 30 compounds (Supp Fig 3) instead of % of rows."""
    sc = subset_compounds()
    cols = {}
    full = read_results("original_full", filename)
    for name, d in [("Original (full)", full), ("Original (full), same 30", full[full["Metadata_broad_sample"].isin(sc)])]:
        cols[name] = d
    for series in ["original_subset", "microsplit_predicted_subset"]:
        for variant, tag in [("own_features", "own features"), ("published_features", "published list")]:
            cols[f"{label(series)}, {tag}"] = read_results(series, filename, variant)
    med, ret = {}, {}
    for name, d in cols.items():
        g = compounds_only(d).groupby("dataset")
        med[name] = g["mean_average_precision"].median()
        if n_by_series:
            n = 90 if name == "Original (full)" else 30
            ret[name] = g["corrected_p_value"].apply(lambda p: (p < 0.05).sum()) / n * 100
        else:
            ret[name] = g["corrected_p_value"].apply(lambda p: (p < 0.05).mean()) * 100
    table = pd.concat({"median mAP": pd.DataFrame(med).round(2), "% p < 0.05": pd.DataFrame(ret).round(1)}, axis=1)
    return table.reindex(DYE_ORDER)


# ================================================================== BR00122249 row-number correction
# The authors' BR00122249 file keeps its row index ("Unnamed: 0"), which their copairs uses as a feature.
CORRECTED_DIR = "corrected_BR00122249"


def corrected_dir(series: str) -> Path:
    return THREE_WAY / series / CORRECTED_DIR


def prepare_corrected_BR00122249() -> pd.DataFrame:
    """Copy each series' BR00122249 input to corrected_BR00122249/ without the row-number column."""
    rows = []
    for series in SERIES_ORDER:
        source = series_dir(series, "published_features") / fs_name(PHASE_PLATE)
        df = pd.read_csv(source, low_memory=False)
        index = df["Unnamed: 0"]
        if not (index.to_numpy() == np.arange(len(df))).all():
            raise ValueError(f"{source}: 'Unnamed: 0' is not the row number 0..{len(df) - 1}")
        out = corrected_dir(series)
        out.mkdir(parents=True, exist_ok=True)
        df.drop(columns="Unnamed: 0").to_csv(out / fs_name(PHASE_PLATE), index=False)
        rows.append({"series": label(series), "from": str(source), "wells": len(df),
                     "row number": f"{index.min()}..{index.max()}",
                     "features, authors' version": sum("Metadata" not in c for c in df.columns),
                     "features, corrected": sum("Metadata" not in c for c in df.columns) - 1})
    return pd.DataFrame(rows)


def corrected_input_dict(series: str) -> dict[str, str]:
    return {str(corrected_dir(series) / fs_name(PHASE_PLATE)): PLATES[PHASE_PLATE][1]}


def read_corrected(series: str, filename: str = "PhenotypicActivity") -> pd.DataFrame:
    stem = (corrected_dir(series) / fs_name(PHASE_PLATE)).as_posix()[:-4]
    agg = pd.read_csv(f"{stem}_Aggregate_result_NegconNorm_mAP_{filename}.csv")
    return agg.assign(dataset=PLATES[PHASE_PLATE][1], plate=PHASE_PLATE, series=series)


def corrected_table(filename: str = "PhenotypicActivity") -> pd.DataFrame:
    """ChromaLive + Hoechst median mAP and % of compounds with p < 0.05: authors' version against corrected."""
    sc = subset_compounds()
    rows = []
    for series in SERIES_ORDER:
        authors = read_results(series, filename)
        authors = authors[authors["plate"] == PHASE_PLATE]
        corrected = read_corrected(series, filename)
        views = [(label(series), authors, corrected)]
        if series == "original_full":
            same = lambda d: d[d["Metadata_broad_sample"].isin(sc)]
            views.append((f"{label(series)}, same 30", same(authors), same(corrected)))
        for name, a, c in views:
            a, c = compounds_only(a), compounds_only(c)
            rows.append({"series": name, "compounds": len(a),
                         ("median mAP", "authors' version"): a["mean_average_precision"].median(),
                         ("median mAP", "corrected"): c["mean_average_precision"].median(),
                         ("% p < 0.05", "authors' version"): (a["corrected_p_value"] < 0.05).mean() * 100,
                         ("% p < 0.05", "corrected"): (c["corrected_p_value"] < 0.05).mean() * 100})
    table = pd.DataFrame(rows).set_index(["series", "compounds"])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table.round({c: (2 if c[0] == "median mAP" else 1) for c in table.columns})

