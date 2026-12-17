"""cpg0039 three-way comparison: Original (full), Original (subset), MicroSplit (subset).

Paths, checks and figures for the cpg0039 notebooks (Garcia-Fossa 2025, live-cell painting). The
analysis itself is the authors' (`original_notebooks/`), called unchanged from the notebooks.

Series keys: original_full, original_subset, microsplit_predicted_subset; for DILI also
original_full_3plates (the published file restricted to the three 2022 plates that have images).
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(REPO), str(HERE / "original_notebooks")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cellpaintmono.plotting import figure_style as ns  # noqa: E402
from cellpaintmono.plotting.three_way import SERIES_ORDER, color, label  # noqa: E402
from cellpaintmono.profiling.compare_selection import compare  # noqa: E402

PUB = Path("/project/cell_paint_mono/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/profiles")
BACK = Path("/project/cell_paint_mono/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/backend")
DOWN = Path("/project/cell_paint_mono/downstream_reproduction/cpg0039")
PROFILES = DOWN / "profiles"  # PROFILING output: <agnp|dili>/profiling/<series>/<batch>/<plate>/
THREE_WAY = DOWN / "three_way"  # <series>/<batch>/... (inputs), checks/, <series>/feature_importance/
CHECKS = THREE_WAY / "checks"
MORPHEUS_JS = HERE / "morpheus" / "morpheus_marker_selection.js"

FULL, SUBSET, PREDICTED = SERIES_ORDER
FULL3 = "original_full_3plates"
DILI_SERIES = [FULL, FULL3, SUBSET, PREDICTED]
LABELS = {FULL3: "Original (full), 3 plates", **{s: label(s) for s in SERIES_ORDER}}
LABELS_DILI = {**LABELS, FULL: "Original (full), 5 plates"}
FULL3_RGB = "rgba(0,158,115,0.45)"  # Original (full) colour, lighter, for the 3-plate side view

AGNP_BATCH, DILI_BATCH = "2021_10_08_AgNPViability", "2022_06_07_DILI"
AGNP_PLATES = ["211008_092824_Plate_1", "211015_065907_Plate_1", "211020_085918_Plate_1"]
DILI_PLATES_2022 = ["220607_092050_Plate_1", "220608_152238_Plate_1", "220617_090443_Plate_1"]
DILI_PLATES_2023 = ["231006_132517_Plate_1", "231011_183822_Plate_1"]
FIELDS = {"agnp": {"full": 16, "subset": 4}, "dili": {"full": 25, "subset": 4}}  # DATA.md
CHANNELS = ["CorrGFP", "CorrPI"]
FEATURE_PREFIXES = ("Cells_", "Cytoplasm_", "Nuclei_")
OPS = ["correlation_threshold", "variance_threshold", "drop_na_columns", "drop_outliers"]
DILI_COLORS = {  # the authors' dili_color map (combat_util.plot_umap_3d)
    "Aspirin": "#1f78b4", "Amiodarone": "#33a02c", "Cyclophosphamide": "#e31a1c", "Etoposide": "#ff7f00",
    "Vehicle-ETP": "rgb(204, 97, 176)", "Non-treated": "rgb(36, 121, 108)", "Lovastatin": "#6a3d9a",
    "Orphenadrine": "#a6cee3", "Tetracycline": "rgb(118, 78, 159)", "DMSO": "rgb(237, 100, 90)",
    "Lactose": "rgb(165, 170, 153)"}
DRUGS = ["Aspirin", "Amiodarone", "Cyclophosphamide", "Etoposide", "Lovastatin", "Orphenadrine"]
PUB8 = ["Cytoplasm_AreaShape_Solidity", "Cytoplasm_Intensity_IntegratedIntensity_CorrPI",
        "Cytoplasm_Texture_Contrast_CorrPI_5_02_256", "Cytoplasm_Texture_Entropy_CorrPI_20_03_256",
        "Cytoplasm_Texture_Entropy_CorrPI_5_02_256", "Nuclei_AreaShape_SpatialMoment_1_3",
        "Nuclei_Granularity_6_CorrGFP", "Nuclei_Intensity_MassDisplacement_CorrGFP"]
FIG3CD = {"3C": "Cytoplasm_Texture_Entropy_CorrPI_20_03_256", "3D": "Nuclei_AreaShape_SpatialMoment_1_3"}

AGNP_FILE = "2_FeatSelect_negconNonTrAndAgNP"
DILI_FILE = "2023_2022_DILI_normalized_to_negcon"


def subtitle(fig, text: str, above_mm: float = 6.5):
    """A plain (not bold) second title line, placed above the plot area (left aligned)."""
    fig.add_annotation(text=text, x=0, y=1, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                       yshift=ns.mm(above_mm), showarrow=False, align="left", font=dict(ns.FONT))
    return fig


def features(df: pd.DataFrame) -> list[str]:
    """Feature columns (CellProfiler compartments), as pycytominer's infer_cp_features finds them."""
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


def readable(name: str) -> str:
    """Feature name with the authors' channel names (they relabel CorrPI / CorrGFP in their figures)."""
    return name.replace("CorrPI", "AO-Red").replace("CorrGFP", "AO-Green")


# ------------------------------------------------------------------ input files


def agnp_path(series: str, stage: str = "pycombat", variant: str = "own") -> Path:
    """AgNP (Fig 3) profile file: stage 'pycombat' or 'selected'; variant 'own' or
    'published_features' (subsets on the 339 features of the published file)."""
    name = AGNP_FILE + ("_pycombat.csv" if stage == "pycombat" else ".csv")
    if series == FULL:
        return PUB / AGNP_BATCH / name
    folder = THREE_WAY / series / ("published_features" if variant == "published_features" else "") / AGNP_BATCH
    return folder / name


def dili_path(series: str, stage: str = "pycombat", variant: str = "own") -> Path:
    """DILI (Fig 4) profile file: stage 'pycombat', 'selected' or 'normalized'."""
    name = {"pycombat": f"{DILI_FILE}_feature_selected_pycombat.csv", "selected": f"{DILI_FILE}_feature_selected.csv",
            "normalized": f"{DILI_FILE}.csv"}[stage]
    if series in (FULL, FULL3):
        return PUB / DILI_BATCH / "concatenate" / name
    folder = THREE_WAY / series / ("published_features" if variant == "published_features" else "")
    return folder / DILI_BATCH / "concatenate" / name


def read_agnp(series: str, stage: str = "pycombat", variant: str = "own") -> pd.DataFrame:
    return pd.read_csv(agnp_path(series, stage, variant))


def read_dili(series: str, stage: str = "pycombat", variant: str = "own") -> pd.DataFrame:
    """DILI profiles; original_full_3plates = the published file, rows of the three 2022 plates."""
    df = pd.read_csv(dili_path(series, stage, variant))
    if series == FULL3:
        df = df[df["Metadata_Plate"].isin(DILI_PLATES_2022)].reset_index(drop=True)
    return df


def _normalized_plate(which: str, series: str, batch: str, plate: str) -> pd.DataFrame:
    return pd.read_csv(PROFILES / which / "profiling" / series / batch / plate / f"{plate}_normalized_negcon.csv.gz")


# Deviation D-39-1 (docs/downstream_deviations.md, decided 2026-12-16): in the subsets, AgNP plate
# 211008 is normalised to its Non-treated wells + the lowest Ag100 dose (9 wells, the rule of the
# other two plates and of the authors' deposited platemap_agnp1), instead of the published figure
# file's 211008 reference (6 DMSO + lowest Ag40 + lowest Ag100), of which the subsets hold only the
# 3 lowest-Ag100 wells. Original (full) keeps the published file.
AGNP_RELABELLED_PLATE = "211008_092824_Plate_1"


def agnp_normalized(series: str, plate: str) -> pd.DataFrame:
    """A subset AgNP plate normalised per plate to its negcon wells (PROFILING settings: mad_robustize,
    epsilon 0). 211008: re-normalised from the annotated per-well profiles with the Non-treated wells
    added to its negcon set (D-39-1). Re-normalising the stored profiles this way reproduces them
    (largest relative difference 3e-16 on all six subset plates)."""
    if plate != AGNP_RELABELLED_PLATE:
        return _normalized_plate("agnp", series, AGNP_BATCH, plate)
    import pycytominer

    folder = PROFILES / "agnp" / "profiling" / series / AGNP_BATCH / plate
    aug = pd.read_csv(folder / f"{plate}_augmented.csv.gz")
    aug.loc[aug["Metadata_Compound"] == "Non-treated", "Metadata_control_type"] = "negcon"
    return pycytominer.normalize(aug, features="infer", samples="Metadata_control_type == 'negcon'",
                                 method="mad_robustize", mad_robustize_epsilon=0)


def agnp_negcon_counts() -> pd.DataFrame:
    """Negcon wells per AgNP plate and series, as used for the normalisation."""
    rows = []
    for series in (SUBSET, PREDICTED):
        for plate in AGNP_PLATES:
            stored = _normalized_plate("agnp", series, AGNP_BATCH, plate)
            used = agnp_normalized(series, plate)
            rows.append({"series": LABELS[series], "plate": plate[:6],
                         "negcon wells before (stored profiles)": int((stored["Metadata_control_type"] == "negcon").sum()),
                         "negcon wells used": int((used["Metadata_control_type"] == "negcon").sum()),
                         "of which Non-treated": int(((used["Metadata_control_type"] == "negcon")
                                                      & (used["Metadata_Compound"] == "Non-treated")).sum())})
    return pd.DataFrame(rows)


def _shared_usable(frames: dict[str, pd.DataFrame], feats: list[str]) -> tuple[list[str], pd.DataFrame]:
    """Deviation D-39-2: one feature list for both subsets. A published feature is left out of both
    if it is blank in any well of either subset, or if either subset has a value beyond +-500 (the
    authors' drop_outliers rule, outlier_cutoff=500, which their own feature selection applies but
    imposing the published list would skip). All wells are kept."""
    import pycytominer

    rows = []
    for series, df in frames.items():
        for f in feats:
            if df[f].isna().any():
                rows.append({"series": LABELS[series], "feature": f, "rule": "blank in a well",
                             "wells": int(df[f].isna().sum())})
        complete = [f for f in feats if not df[f].isna().any()]
        kept = pycytominer.feature_select(df[[c for c in df.columns if c.startswith("Metadata_")] + complete],
                                          features=complete, operation=["drop_outliers"], outlier_cutoff=500)
        for f in complete:
            if f not in kept.columns:
                rows.append({"series": LABELS[series], "feature": f, "rule": "value beyond 500 (drop_outliers)",
                             "wells": int((df[f].abs() > 500).sum())})
    dropped = pd.DataFrame(rows, columns=["series", "feature", "rule", "wells"])
    out = set(dropped["feature"])
    return [f for f in feats if f not in out], dropped


def prepare_published_feature_inputs() -> pd.DataFrame:
    """Subsets on the published feature list: normalised profiles -> published features -> pyComBat.

    Needed because each subset's own selection keeps only 1-2 of the paper's 8 Fig 3B features and
    a UMAP fitted on Original (full) can only place profiles with its 456 features. Both subsets use
    the same features (D-39-2): published features blank in a well or beyond +-500 in either subset
    are left out of both (listed in published_features_dropped.csv); every well is kept. AgNP 211008
    uses its relabelled controls (D-39-1). Writes <three_way>/<series>/published_features/.
    """
    from scripts_notebooks_fossa.pycombat_umap import combat_util

    rows, dropped_all = [], []
    full_agnp = features(pd.read_csv(agnp_path(FULL), nrows=0))
    full_dili = features(pd.read_csv(dili_path(FULL), nrows=0))
    agnp = {s: pd.concat([agnp_normalized(s, p) for p in AGNP_PLATES], ignore_index=True) for s in (SUBSET, PREDICTED)}
    dili = {s: pd.read_csv(dili_path(s, "normalized"), index_col=0) for s in (SUBSET, PREDICTED)}
    for assay, frames, feats, path in [("AgNP", agnp, full_agnp, agnp_path), ("DILI", dili, full_dili, dili_path)]:
        used, dropped = _shared_usable(frames, feats)
        dropped_all.append(dropped.assign(assay=assay))
        for series, df in frames.items():
            meta = [c for c in df.columns if c.startswith("Metadata_")]
            df = df[meta + used].reset_index(drop=True)
            out = path(series, "pycombat", "published_features")
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path(series, "selected", "published_features"))
            combat_util.pycombat_generator(df.copy(), well_column="Metadata_Well",
                                           batch_column="Metadata_Plate").to_csv(out)
            rows.append({"series": series, "assay": assay, "wells": len(df), "published features": len(feats),
                         "features used (both subsets)": len(used)})
    dropped_all = pd.concat(dropped_all, ignore_index=True)
    for series in (SUBSET, PREDICTED):
        dropped_all.to_csv(THREE_WAY / series / "published_features" / "published_features_dropped.csv", index=False)
    return pd.DataFrame(rows)


def published_features_dropped() -> pd.DataFrame:
    """Published features left out of both subsets, with the series and rule that removed them."""
    return pd.read_csv(THREE_WAY / SUBSET / "published_features" / "published_features_dropped.csv")


# ------------------------------------------------------------------ feature selection check


def dropped_by_rule(profiles: pd.DataFrame, ops=OPS, **kwargs) -> pd.DataFrame:
    """Which rule removed each feature (pycytominer 0.2.0).

    0.2.0 runs every operation on all features and drops the union, so each operation is run on
    its own here and a feature can appear under several rules. (bin/pycytominer_step has the same
    logic but needs PyYAML, which this environment lacks.)
    """
    import pycytominer

    kwargs = {"outlier_cutoff": 500, **kwargs}
    feats = features(profiles)
    rows = []
    for op in ops:
        kept = pycytominer.feature_select(profiles, operation=[op], **kwargs)
        rows += [{"feature": f, "rule": op} for f in feats if f not in kept.columns]
    table = pd.DataFrame(rows, columns=["feature", "rule"])
    kept_all = pycytominer.feature_select(profiles, operation=list(ops), **kwargs)
    expected = {f for f in feats if f not in kept_all.columns}
    assert set(table["feature"]) == expected, "per-rule lists do not reproduce feature_select"
    return table


def full_agnp_normalized() -> pd.DataFrame:
    """Original (full) AgNP before feature selection, remade (not deposited).

    Backend per-well means + the figure file's labels + per-plate mad_robustize to negcon
    (epsilon 0). Its feature selection gives 338 of the 339 published features.
    """
    import pycytominer

    cache = CHECKS / "original_full_agnp_normalized_negcon.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    frames = []
    for plate in AGNP_PLATES:
        agg = pd.read_csv(BACK / AGNP_BATCH / plate / f"{plate}.csv")
        pm = pd.read_csv(HERE / "profiling" / "platemaps_agnp_figure" / f"{plate}.txt", sep="\t")
        pm.columns = ["Metadata_Well" if c == "well_position" else f"Metadata_{c}" for c in pm.columns]
        ann = pm.merge(agg, on="Metadata_Well", how="inner")
        norm = pycytominer.normalize(ann, features="infer", samples="Metadata_control_type == 'negcon'",
                                     method="mad_robustize", mad_robustize_epsilon=0)
        frames.append(norm)
    df = pd.concat(frames, ignore_index=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def joined_normalized(which: str, series: str) -> pd.DataFrame:
    """The table each series' feature selection ran on (before selection)."""
    if which == "agnp":
        if series == FULL:
            return full_agnp_normalized()
        return pd.concat([agnp_normalized(series, p) for p in AGNP_PLATES], ignore_index=True)
    return pd.read_csv(dili_path(series, "normalized"), index_col=None if series == FULL else 0)


def blank_features(which: str, series: str) -> pd.DataFrame | None:
    """Features left out before pyComBat because they were blank in some well (prepare_figure_inputs)."""
    if which != "dili" or series == FULL:
        return None
    path = dili_path(series, "selected").with_name(f"{DILI_FILE}_feature_selected_blank_features.csv")
    return pd.read_csv(path) if path.exists() else None


def feature_selection(which: str):
    """Feature-selection comparison for 'agnp' or 'dili' (cached in <three_way>/checks/).

    Returns (compare_selection result, {series: table of feature, rule}). Kept = the features of
    the pyComBat file each notebook reads; rules recomputed on each series' joined normalised
    table, plus the features left blank in a well for the subsets.
    """
    CHECKS.mkdir(parents=True, exist_ok=True)
    read = read_agnp if which == "agnp" else read_dili
    kept = {s: features(read(s)) for s in SERIES_ORDER}
    dropped = {}
    for s in SERIES_ORDER:
        cache = CHECKS / f"{which}_dropped_{s}.csv"
        if cache.exists():
            table = pd.read_csv(cache)
        else:
            table = dropped_by_rule(joined_normalized(which, s))
            blank = blank_features(which, s)
            if blank is not None:
                table = pd.concat([table, pd.DataFrame({"feature": blank["feature"],
                                                        "rule": "blank in a well (left out before pyComBat)"})])
            table.to_csv(cache, index=False)
        dropped[s] = table
    measurable = sorted(set(features(joined_normalized(which, SUBSET))) & set(features(joined_normalized(which, PREDICTED))))
    result = compare(kept, measurable=measurable, dropped=dropped, channels=CHANNELS)
    return result, dropped


def own_stand_ins(which: str, wanted: list[str], series_list: list[str] | None = None) -> pd.DataFrame:
    """Per series and wanted feature: kept by its own selection? If not, the rule(s) that removed
    it and the kept feature most correlated with it (signed Pearson r, table before selection).
    Needs the drop tables of feature_selection(which).
    """
    read = read_agnp if which == "agnp" else read_dili
    rows = []
    for s in series_list or SERIES_ORDER:
        kept = features(read(s))
        dropped = pd.read_csv(CHECKS / f"{which}_dropped_{s}.csv")
        norm = None
        for f in wanted:
            if f in kept:
                rows.append({"series": s, "feature": f, "kept": True, "rule": "", "stand_in": f, "r": 1.0})
                continue
            norm = joined_normalized(which, s) if norm is None else norm
            rule = ", ".join(sorted(set(dropped.loc[dropped["feature"] == f, "rule"]))) or "not in the table"
            if f not in norm.columns:
                rows.append({"series": s, "feature": f, "kept": False, "rule": rule, "stand_in": None, "r": np.nan})
                continue
            r = norm[kept].corrwith(norm[f])
            best = r.abs().idxmax()
            rows.append({"series": s, "feature": f, "kept": False, "rule": rule, "stand_in": best, "r": r[best]})
    return pd.DataFrame(rows)


def selection_summary(result) -> pd.DataFrame:
    """The counts table with plain labels."""
    t = result.counts.copy()
    for s in SERIES_ORDER[::-1]:
        t["comparison"] = t["comparison"].str.replace(s, LABELS[s], regex=False)
    return t.set_index("comparison")


def rule_counts(dropped: dict) -> pd.DataFrame:
    """Features removed by each rule, per series (a feature can count under several rules)."""
    t = pd.DataFrame({LABELS[s]: d.groupby("rule")["feature"].nunique() for s, d in dropped.items()})
    return t.fillna(0).astype(int)


# ------------------------------------------------------------------ cell counts


def _dili_full_counts() -> pd.DataFrame:
    """Cells and fields per well of the published DILI data (all 5 plates).

    2022 plates: the backend per-well files; 2023 plates have no backend file, so their counts come
    from the authors' per-plate databases (Per_Image).
    """
    import sqlite3

    frames = []
    for plate in DILI_PLATES_2022:
        agg = pd.read_csv(BACK / DILI_BATCH / plate / f"{plate}.csv",
                          usecols=["Metadata_Plate", "Metadata_Well", "Metadata_Site_Count", "Metadata_Object_Count"])
        frames.append(agg)
    for plate in DILI_PLATES_2023:
        con = sqlite3.connect(f"file:{PUB / DILI_BATCH / (plate + '.db')}?mode=ro", uri=True)
        t = pd.read_sql("SELECT Image_Metadata_Well AS Metadata_Well, COUNT(*) AS Metadata_Site_Count, "
                        "SUM(Image_Count_Cells) AS Metadata_Object_Count FROM Per_Image GROUP BY Image_Metadata_Well", con)
        con.close()
        frames.append(t.assign(Metadata_Plate=plate))
    return pd.concat(frames, ignore_index=True)


def cell_counts(which: str) -> pd.DataFrame:
    """Cells per well of the figure wells, per series: as measured and scaled to a whole well
    (subsets x 16/4 for AgNP, x 25/4 for DILI)."""
    f = FIELDS[which]
    rows = []
    for s in SERIES_ORDER:
        if which == "agnp":
            df = read_agnp(s)
            df = df[(df["Metadata_Compound"] == "Non-treated") | (df["Metadata_NPSize_nm"] == 100)]
            df = df.assign(group=np.where(df["Metadata_Compound"] == "Non-treated", "Non-treated",
                                          "Ag100 " + df["Metadata_Concentration_uM"].map(lambda c: f"{c:g}") + " µM"))
            counts = df[["Metadata_Plate", "Metadata_Well", "group", "Metadata_Site_Count", "Metadata_Object_Count"]]
        else:
            df = read_dili(s, "normalized") if s != FULL else read_dili(FULL)
            df = df.assign(group=df["Metadata_compound"])
            if s == FULL:
                counts = df[["Metadata_Plate", "Metadata_Well", "group"]].merge(
                    _dili_full_counts(), on=["Metadata_Plate", "Metadata_Well"], how="left")
            else:
                per_plate = pd.concat([_normalized_plate("dili", s, DILI_BATCH, p)[
                    ["Metadata_Plate", "Metadata_Well", "Metadata_Site_Count", "Metadata_Object_Count"]]
                    for p in DILI_PLATES_2022])
                counts = df[["Metadata_Plate", "Metadata_Well", "group"]].merge(
                    per_plate, on=["Metadata_Plate", "Metadata_Well"], how="left")
        counts = counts.rename(columns={"Metadata_Site_Count": "fields", "Metadata_Object_Count": "cells"})
        factor = 1.0 if s == FULL else f["full"] / f["subset"]
        rows.append(counts.assign(series=s, cells_scaled=counts["cells"] * factor))
    return pd.concat(rows, ignore_index=True)


def cell_count_table(counts: pd.DataFrame, plates: list[str] | None = None) -> pd.DataFrame:
    """Median cells per well per group: as measured and scaled, three series side by side."""
    c = counts if plates is None else counts[counts["Metadata_Plate"].isin(plates)]
    t = c.pivot_table(index="group", columns="series", values=["cells", "cells_scaled"], aggfunc="median")
    t = t.reindex(columns=[(v, s) for v in ["cells", "cells_scaled"] for s in SERIES_ORDER])
    t.columns = [f"{'as measured' if v == 'cells' else 'scaled to whole well'}: {LABELS[s]}" for v, s in t.columns]
    t = t.drop(columns=[f"scaled to whole well: {LABELS[FULL]}"])
    t["wells"] = c[c["series"] == SUBSET].groupby("group").size()
    return t.round(0)


def cell_count_figure(counts: pd.DataFrame, order: list[str], title: str, plates: list[str] | None = None):
    """Cells per well per group, box per series: as measured (left) and subsets scaled (right)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    c = counts if plates is None else counts[counts["Metadata_Plate"].isin(plates)]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["As measured", "Subsets scaled to a whole well"],
                        horizontal_spacing=0.08)
    for col, value in enumerate(["cells", "cells_scaled"], start=1):
        for s in SERIES_ORDER:
            d = c[c["series"] == s]
            fig.add_trace(go.Box(x=d["group"], y=d[value], name=label(s), legendgroup=s, showlegend=col == 1,
                                 marker=dict(color=color(s), size=2), line=dict(color=color(s), width=ns.LINE_PT),
                                 fillcolor=color(s, 0.3), boxpoints="all", jitter=0.4, pointpos=0), row=1, col=col)
        fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=45, row=1, col=col)
    fig.update_yaxes(title="Cells per well", row=1, col=1)
    fig.update_layout(boxmode="group", boxgap=0.15, boxgroupgap=0.05, title=title,
                      margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(9), b=ns.mm(30)))
    ns.legend_below(fig, below_mm=24, height_mm=90)
    fig.update_layout(width=ns.mm(180), height=ns.mm(90))
    return ns.apply(fig)


# ------------------------------------------------------------------ Morpheus, seeds, display


def morpheus(df: pd.DataFrame, feats: list[str], class_col: str, a: str, b: str, n: int) -> pd.DataFrame:
    """Morpheus 'Marker Selection', metric T-Test, n markers in each direction (Morpheus's own JS).

    Returns one row per feature: feature, score (t of a vs b), selected (1 = in the top n of
    either direction). Same call as the A3 notebooks (Morpheus_marker_selection.ipynb).
    """
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.csv"), os.path.join(tmp, "out.csv")
        df[[class_col] + feats].to_csv(inp, index=False)
        subprocess.run(["node", str(MORPHEUS_JS), inp, class_col, a, b, str(n), out], check=True,
                       capture_output=True, text=True)
        return pd.read_csv(out)


@contextlib.contextmanager
def rf_seed(module, seed: int):
    """Run the authors' random-forest helper with another seed (seed-spread check only).

    Their helpers fix random_state in every iteration, so all 100 iterations are the same model;
    here both seeds are replaced by `seed` inside `module` for the block.
    """
    rf_cls, split = module.RandomForestClassifier, getattr(module, "train_test_split", None)

    def forest(*args, **kwargs):
        kwargs["random_state"] = seed
        return rf_cls(*args, **kwargs)

    def splitter(*args, **kwargs):
        kwargs["random_state"] = seed
        return split(*args, **kwargs)

    module.RandomForestClassifier = forest
    if split is not None:
        module.train_test_split = splitter
    try:
        yield
    finally:
        module.RandomForestClassifier = rf_cls
        if split is not None:
            module.train_test_split = split


@contextlib.contextmanager
def quiet(prints: bool = True):
    """Switch off figure display (and printing, if `prints`) inside the block: the authors'
    helpers plot and print on every call, which would be 100+ figures in the seed loops."""
    import io

    import matplotlib.pyplot as plt

    show = plt.show
    plt.show = lambda *a, **k: plt.close("all")
    try:
        if prints:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        else:
            yield
    finally:
        plt.show = show
        plt.close("all")


def show_feature_selection(which: str, details: bool = True):
    """Display the feature-selection comparison of 'agnp' or 'dili' (counts, rules, differing features)."""
    from IPython.display import Markdown, display

    result, dropped = feature_selection(which)
    display(Markdown("**Features kept, and shared between series** (features every series measures; "
                     f"{len(result.outside_measurable)} features of Original (full) are outside that set)"))
    display(selection_summary(result))
    display(Markdown("**Features removed by each rule** (a feature can be removed by more than one rule)"))
    display(rule_counts(dropped))
    if details:
        t = result.features.rename(columns={f"kept_{s}": f"kept: {LABELS[s]}" for s in SERIES_ORDER}
                                   ).rename(columns={f"removed_by_{s}": f"removed by: {LABELS[s]}" for s in SERIES_ORDER})
        display(Markdown(f"**The {len(t)} features not kept by all three series**, with the rule(s) that removed "
                         "each one in each series (empty = kept)"))
        display(t)
    return result, dropped


def spread_text(values) -> str:
    """'min-max (median)' of a list of numbers, for the seed-spread columns."""
    v = pd.Series(values, dtype=float)
    vals = v.dropna()
    dec = next((d for d in range(4) if (vals - vals.round(d)).abs().max() < 1e-9), 3)
    fmt = lambda x: f"{x:.{dec}f}"
    return f"{fmt(v.min())}–{fmt(v.max())} (median {fmt(v.median())})"


# ------------------------------------------------------------------ UMAP placement (D4)

UMAP_PARAMS = dict(n_neighbors=15, min_dist=0.5, metric="cosine", init="random")  # the authors' settings


def umap_place(full_df: pd.DataFrame, others: dict[str, pd.DataFrame], n_components: int, seed: int = 0):
    """Fit the authors' UMAP on Original (full), place the other series into it (decision D4).

    The authors' 100 runs use one seed and give the same map, so one run is enough. The map uses
    the features of full_df that every other series has (published feature list version: 446 of the
    456 DILI features since D-39-2; with all 456 when the others have them all).
    """
    from umap import UMAP

    feats = [f for f in features(full_df) if all(f in df.columns for df in others.values())]
    reducer = UMAP(n_components=n_components, random_state=seed, **UMAP_PARAMS).fit(full_df[feats])
    cols = [str(i) for i in range(n_components)]
    meta = ["Metadata_Plate", "Metadata_Well", "Metadata_compound", "Metadata_concentration_uM"]
    frames = [pd.DataFrame(reducer.embedding_, columns=cols).assign(**full_df[meta].to_dict("series"), series=FULL)]
    for s, df in others.items():
        xy = reducer.transform(df[feats])
        frames.append(pd.DataFrame(xy, columns=cols).assign(**df[meta].reset_index(drop=True).to_dict("series"), series=s))
    return pd.concat(frames, ignore_index=True)


def map_numbers(coords: pd.DataFrame, series_list: list[str], same_map: bool = True) -> pd.DataFrame:
    """Per series: % of wells whose nearest other well of the same series is the same treatment,
    and (same_map only) the distance to the same plate/well in Original (full), as % of the median
    distance between two Original (full) wells.
    """
    from scipy.spatial.distance import cdist, pdist

    dims = [c for c in ["0", "1", "2"] if c in coords.columns]
    full = coords[coords["series"] == FULL]
    scale = np.median(pdist(full[dims].to_numpy()))
    rows = []
    for s in series_list:
        d = coords[coords["series"] == s].reset_index(drop=True)
        dist = cdist(d[dims].to_numpy(), d[dims].to_numpy())
        np.fill_diagonal(dist, np.inf)
        nn = dist.argmin(axis=1)
        key = d["Metadata_compound"].astype(str) + " " + d["Metadata_concentration_uM"].astype(str)
        row = {"series": s, "wells": len(d), "same treatment as nearest well (%)": 100 * (key.values == key.values[nn]).mean()}
        if same_map and s not in (FULL, FULL3):  # only meaningful when all series share one map
            m = d.merge(full, on=["Metadata_Plate", "Metadata_Well"], suffixes=("", "_full"))
            gap = np.sqrt(((m[dims].to_numpy() - m[[f"{c}_full" for c in dims]].to_numpy()) ** 2).sum(axis=1))
            row["distance to same well in Original (full) (% of typical distance)"] = 100 * np.median(gap) / scale
        rows.append(row)
    return pd.DataFrame(rows)


def umap_figure(coords: pd.DataFrame, series_list: list[str], title: str, dims=("0", "1"), labels=None,
                background: bool = True):
    """One panel per series: wells coloured by drug (the authors' colours), size by dose; in each
    subset panel the Original (full) wells are drawn in light grey underneath (same map)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = labels or LABELS_DILI
    n = len(series_list)
    ncol = 2 if n > 2 else n
    nrow = int(np.ceil(n / ncol))
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[labels[s] for s in series_list],
                        horizontal_spacing=0.06, vertical_spacing=0.09)
    x, y = dims
    full = coords[coords["series"] == FULL]
    shown = set()
    for i, s in enumerate(series_list):
        r, c = i // ncol + 1, i % ncol + 1
        d = coords[coords["series"] == s]
        if background and s != FULL:  # background=False: each series has its own map
            fig.add_trace(go.Scatter(x=full[x], y=full[y], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(color="rgb(225,225,225)", size=3)), row=r, col=c)
        for drug, g in d.groupby("Metadata_compound"):
            fig.add_trace(go.Scatter(
                x=g[x], y=g[y], mode="markers", name=drug, legendgroup=drug, showlegend=False,
                hovertext=g["Metadata_Plate"].str[:6] + " " + g["Metadata_Well"] + " " + g["Metadata_concentration_uM"].astype(str) + " µM",
                marker=dict(color=DILI_COLORS.get(drug, "grey"), size=np.where(g["Metadata_concentration_uM"] >= 10, 5.5, 3.5),
                            line=dict(color=color(FULL if s == FULL3 else s), width=0.6))), row=r, col=c)
            if drug not in shown:  # legend entry without series outline
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=drug, legendgroup=drug,
                                         marker=dict(color=DILI_COLORS.get(drug, "grey"), size=5)), row=1, col=1)
            shown.add(drug)
        fig.update_xaxes(showticklabels=False, row=r, col=c)
        fig.update_yaxes(showticklabels=False, row=r, col=c)
    height = 75 * nrow + 20
    fig.update_layout(title=dict(text=title, yref="container", y=1, yanchor="top", pad=dict(t=ns.mm(1.5))),
                      margin=dict(l=ns.mm(4), r=ns.mm(2), t=ns.mm(17), b=ns.mm(16)))
    ns.legend_below(fig, below_mm=4, height_mm=height)
    fig.update_layout(width=ns.mm(180), height=ns.mm(height), legend_itemsizing="constant")
    fig = ns.apply(fig)
    for i, s in enumerate(series_list):  # panel titles in the series colour
        fig.layout.annotations[i].font.color = color(FULL if s == FULL3 else s)
    return subtitle(fig, "Axes: UMAP 1 (x), UMAP 2 (y). Large markers 10 µM, small 1 µM; outline = series.", above_mm=7)


def umap3d_figure(coords: pd.DataFrame, series_list: list[str], title: str, labels=None):
    """Fig 4A as a 3D map: Original (full) and the placed subsets in one scene; colour = drug
    (the authors' colours), marker symbol = series, size = dose."""
    import plotly.graph_objects as go

    labels = labels or LABELS_DILI
    symbols = {FULL: "circle", FULL3: "circle", SUBSET: "diamond", PREDICTED: "square"}
    fig = go.Figure()
    for s in series_list:
        d = coords[coords["series"] == s]
        for drug, g in d.groupby("Metadata_compound"):
            fig.add_trace(go.Scatter3d(
                x=g["0"], y=g["1"], z=g["2"], mode="markers", showlegend=False,
                hovertext=f"{drug}, {labels[s]}: " + g["Metadata_Plate"].str[:6] + " " + g["Metadata_Well"],
                marker=dict(color=DILI_COLORS.get(drug, "grey"), symbol=symbols[s],
                            size=np.where(g["Metadata_concentration_uM"] >= 10, 4, 2.5),
                            line=dict(color=color(s), width=1))))
    for drug in sorted(coords["Metadata_compound"].unique()):  # legend: colour = drug ...
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name=drug,
                                   marker=dict(color=DILI_COLORS.get(drug, "grey"), size=4)))
    for s in series_list:  # ... symbol = series
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name=labels[s],
                                   marker=dict(color="white", symbol=symbols[s], size=4, line=dict(color=color(s), width=2))))
    axis = dict(showticklabels=False, title_font=dict(ns.FONT), backgroundcolor="white", gridcolor="rgb(220,220,220)")
    fig.update_layout(title=title, scene=dict(xaxis=dict(title="UMAP 1", **axis), yaxis=dict(title="UMAP 2", **axis),
                                              zaxis=dict(title="UMAP 3", **axis)),
                      margin=dict(l=0, r=0, t=ns.mm(8), b=0), width=ns.mm(180), height=ns.mm(110))
    fig = ns.apply(fig)
    fig.update_layout(legend=dict(orientation="v", x=1.0, xanchor="right", y=0.5, yanchor="middle"))
    return fig


# ------------------------------------------------------------------ Fig 3 figures


def agnp_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Ag100 + Non-treated wells with the Fig 3C/3D group label (Negative control = Non-treated)."""
    d = df[(df["Metadata_Compound"] == "Non-treated") | (df["Metadata_NPSize_nm"] == 100.0)].reset_index(drop=True)
    d["Metadata_Group"] = np.where(d["Metadata_Compound"] == "Non-treated", "Negative control",
                                   "Ag100 " + d["Metadata_Concentration_uM"].map(lambda c: f"{c:g}") + " µM")
    return d


AG100_ORDER = ["Negative control"] + [f"Ag100 {c:g} µM" for c in [0.009, 0.017, 0.035, 0.069, 0.139, 0.278, 0.556, 1.111]]


def fold_change_figure(fc: pd.DataFrame, title: str, bold: list[str] | None = None, order: list[str] | None = None,
                       note: str | None = None):
    """Fig 3B bars: median treated - median Non-treated per feature, three series side by side.

    fc: rows = features, columns = series keys (NaN = feature not in that series' file).
    """
    import plotly.graph_objects as go

    bold = bold or []
    order = order or fc[FULL].sort_values().index.tolist()
    ticks = [f"<b>{readable(f)}</b>" if f in bold else readable(f) for f in order]
    fig = go.Figure()
    for s in SERIES_ORDER[::-1]:  # horizontal groups stack bottom-up: Original (full) ends on top
        if s not in fc.columns:
            continue
        fig.add_bar(y=ticks, x=fc.loc[order, s], orientation="h", name=label(s),
                    marker=dict(color=color(s, 0.5), line=dict(color=color(s), width=ns.LINE_PT)))
    fig.add_vline(x=0, line=dict(color="black", width=ns.AXIS_PT))
    height = min(ns.MAX_HEIGHT_MM, max(60, 30 + 4.4 * len(order)))
    fig.update_layout(title=title, barmode="group", bargap=0.25, bargroupgap=0.05, legend_traceorder="reversed",
                      margin=dict(l=ns.mm(4), r=ns.mm(3), t=ns.mm(14 if note else 7), b=ns.mm(18)))
    fig.update_xaxes(title="AgNP fold change related to negative control (0)")
    ns.legend_below(fig, below_mm=10, height_mm=height)
    fig.update_layout(width=ns.mm(180), height=ns.mm(height))
    fig = ns.apply(fig)
    return subtitle(fig, note, above_mm=2) if note else fig


def dose_box_figure(long: pd.DataFrame, feature: str, stars: pd.DataFrame, title: str):
    """Fig 3C/3D: one box per dose and series (wells as points); * = p < 0.05 (the test the
    authors' helper chose for that series) vs the negative control of the same series."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for s in SERIES_ORDER:
        d = long[long["series"] == s]
        fig.add_trace(go.Box(x=d["Metadata_Group"], y=d[feature], name=label(s), offsetgroup=s,
                             marker=dict(color=color(s), size=2.2), line=dict(color=color(s), width=ns.LINE_PT),
                             fillcolor=color(s, 0.3), boxpoints="all", jitter=0.35, pointpos=0))
    top = long[feature].max()
    span = top - long[feature].min()
    for k, s in enumerate(SERIES_ORDER):
        st = stars[(stars["series"] == s) & stars["significant"]]
        fig.add_trace(go.Scatter(x=st["dose"], y=[top + span * (0.06 + 0.06 * k)] * len(st), mode="text",
                                 text=["*"] * len(st), textfont=dict(color=color(s), size=ns.FONT_PT + 2),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(boxmode="group", title=title, margin=dict(l=ns.mm(14), r=ns.mm(2), t=ns.mm(7), b=ns.mm(30)))
    fig.update_xaxes(categoryorder="array", categoryarray=AG100_ORDER, tickangle=45)
    fig.update_yaxes(title="Value per well (robust z-score)")
    ns.legend_below(fig, below_mm=22, height_mm=80)
    fig.update_layout(width=ns.mm(180), height=ns.mm(80))
    return ns.apply(fig)


def tsne_figure(coords: dict[str, pd.DataFrame], title: str, color_col="Metadata_Concentration_uM"):
    """Fig 3A: one t-SNE per series (t-SNE cannot place new points into an existing map, so each
    series has its own map), wells coloured by dose (the authors' Plasma scale)."""
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(coords), subplot_titles=[label(s) for s in coords], horizontal_spacing=0.05)
    doses = sorted(pd.concat([d[color_col] for d in coords.values()]).unique())
    palette = px.colors.sample_colorscale("Plasma", np.linspace(0, 0.92, len(doses)))
    for c, (s, d) in enumerate(coords.items(), start=1):
        for dose, colr in zip(doses, palette):
            g = d[d[color_col] == dose]
            name = "Non-treated" if dose == 0 else f"Ag100 {dose:g} µM"
            fig.add_trace(go.Scatter(x=g["0"], y=g["1"], mode="markers", name=name, legendgroup=name,
                                     showlegend=False, marker=dict(color=colr, size=4, line=dict(color=color(s), width=0.5))),
                          row=1, col=c)
            if c == 1:  # legend entry without series outline
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, legendgroup=name,
                                         marker=dict(color=colr, size=5)), row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=1, col=c)
        fig.update_yaxes(showticklabels=False, row=1, col=c)
    fig.update_layout(title=title, margin=dict(l=ns.mm(3), r=ns.mm(2), t=ns.mm(16), b=ns.mm(20)))
    ns.legend_below(fig, below_mm=8, height_mm=75)
    fig.update_layout(width=ns.mm(180), height=ns.mm(75), legend_itemsizing="constant")
    fig = ns.apply(fig)
    for i, s in enumerate(coords):
        fig.layout.annotations[i].font.color = color(s)
    return subtitle(fig, "Axes: t-SNE 1 (x), t-SNE 2 (y); each series has its own map; outline = series.", above_mm=7)


def neighbour_same_group(coords: pd.DataFrame, group_col: str, dims=("0", "1")) -> float:
    """% of wells whose nearest other well (in the map) has the same group (dose / treatment)."""
    from scipy.spatial.distance import cdist

    x = coords[list(dims)].to_numpy()
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    g = coords[group_col].to_numpy()
    return float(100 * (g == g[d.argmin(axis=1)]).mean())


# ------------------------------------------------------------------ Fig 4E/4F figure

GROUPS = ["Intensity", "Texture", "Granularity", "RadialDistribution", "Correlation", "AreaShape"]


def fold_change_pub8(series: str) -> pd.Series:
    """Fig 3B fold change of the paper's 8 features: median of the Ag100 0.556 + 1.111 uM wells
    minus median of the Non-treated wells (subsets: published feature list version)."""
    df = read_agnp(series, variant="published_features")
    d = df[(df["Metadata_Compound"] == "Non-treated")
           | ((df["Metadata_NPSize_nm"] == 100) & df["Metadata_Concentration_uM"].isin([0.556, 1.111]))]
    med = d.groupby("Metadata_Compound")[PUB8].median()
    return med.loc["AgNP"] - med.loc["Non-treated"]


def subgroup_percent(feature_list: list[str]) -> dict:
    """% of the features in each of the six groups (the authors' feat_importance_plot functions)."""
    sys.path.append(str(HERE / "original_notebooks"))
    from scripts_notebooks_fossa.machine_learning import feat_importance_plot as FIP

    if not feature_list:
        return {g: 0 for g in GROUPS}
    _, per_group, _ = FIP.feats_per_compartment_per_group_per_channel(
        ["Cells", "Cytoplasm", "Nuclei"], feature_list, GROUPS, CHANNELS)
    _, pct = FIP.count_list_of_sublists(per_group, len(feature_list))
    return dict(zip(GROUPS, pct))


def subgroup_figure(pct: pd.DataFrame, title: str, panels: list[str], panel_col: str = "drug",
                    published: pd.DataFrame | None = None, series_list=None, labels=None,
                    paper_label: str = "Paper (5 plates)"):
    """Fig 4E / 4F: % of the matching features in each feature group, one panel per drug (or
    drug + direction), bars per series; the paper's value as an open black diamond."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    series_list = series_list or DILI_SERIES
    labels = labels or LABELS_DILI
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=panels, shared_yaxes=True,
                        horizontal_spacing=0.04, vertical_spacing=0.16)
    for i, p in enumerate(panels):
        r, c = i // ncol + 1, i % ncol + 1
        d = pct[pct[panel_col] == p].set_index("series")
        for s in series_list:
            if s not in d.index:
                continue
            col = FULL3_RGB if s == FULL3 else color(s, 0.55)
            line = color(FULL) if s == FULL3 else color(s)
            fig.add_bar(x=GROUPS, y=[d.loc[s, g] for g in GROUPS], name=labels[s], legendgroup=s,
                        showlegend=i == 0, offsetgroup=s, marker=dict(color=col, line=dict(color=line, width=ns.LINE_PT)),
                        row=r, col=c)
        if published is not None and p in published.index:
            fig.add_trace(go.Scatter(x=GROUPS, y=[published.loc[p].get(g, 0) for g in GROUPS], mode="markers",
                                     name=paper_label, legendgroup="paper", showlegend=i == 0,
                                     marker=dict(symbol="diamond-open", color="black", size=5)), row=r, col=c)
        fig.update_xaxes(tickangle=45, tickvals=GROUPS,
                         ticktext=["Intensity", "Texture", "Granularity", "Radial", "Correlation", "AreaShape"],
                         row=r, col=c)
        fig.update_yaxes(title="% of matching features" if c == 1 else None, row=r, col=c)
    height = 62 * nrow + 18
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.0, title=title,
                      margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(9), b=ns.mm(26)))
    ns.legend_below(fig, below_mm=18, height_mm=height)
    fig.update_layout(width=ns.mm(180), height=ns.mm(height))
    return ns.apply(fig)
