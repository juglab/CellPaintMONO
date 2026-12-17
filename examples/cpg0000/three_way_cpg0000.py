"""cpg0000 three-way helpers: series loaders, seeded copairs null, tables and figures.

The analysis is the authors' (`utils.py` and their notebook cells, copied by
build_3way_notebooks.py). Runs: original_full (published profiles), original_full_subset_wells
(published, subset wells only), original_subset and microsplit_predicted_subset (our PROFILING).
"""

from __future__ import annotations

import contextlib
import functools
import glob
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cellpaintmono.plotting import figure_style as ns  # noqa: E402
from cellpaintmono.plotting.three_way import SERIES_ORDER  # noqa: E402
from cellpaintmono.profiling.compare_selection import compare  # noqa: E402

AUTHORS = Path("/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods")
PUBLISHED = AUTHORS / "profiles"
DOWN = Path("/project/cell_paint_mono/downstream_reproduction/cpg0000")
PROFILES = DOWN / "profiles" / "profiling"  # <series>/<batch>_<design>/[<plate>/]
A3_OUT = DOWN / "original_full"  # A3 run on the published data (experiment-metadata.tsv etc.)
THREE_WAY = DOWN / "three_way"
MANIFEST = Path("/project/cell_paint_mono/claude/cpg0000-jump-pilot/split_manifest.csv")
BACKEND_SITES = THREE_WAY / "BR00116991_published_cells_per_site.csv"  # Image.Count_Cells of the published SQLite

BATCH = "2020_11_04_CPJUMP1"
DESIGNS = ["gene_subset", "random_wells"]
FILETYPE = "normalized_feature_select_negcon_batch.csv.gz"
FULL, SUBSET, PREDICTED = SERIES_ORDER
FULL_WELLS = "original_full_subset_wells"
RUNS = [FULL, FULL_WELLS, SUBSET, PREDICTED]
RUN_LABELS = {FULL: "Original (full)", FULL_WELLS: "Original (full), subset wells",
              SUBSET: "Original (subset)", PREDICTED: "MicroSplit (subset)"}
RUN_RGB = {FULL: ns.SERIES_RGB[FULL], FULL_WELLS: (0, 90, 66),  # a darker shade of the full green
           SUBSET: ns.SERIES_RGB[SUBSET], PREDICTED: ns.SERIES_RGB[PREDICTED]}
FIELDS = {"full": 9, "subset": 2}  # fields of view per well (DATA.md: sites 3 and 7 of 9)
SUBSET_SITES = (3, 7)
CHANNELS = ["DNA", "ER", "RNA", "AGP", "Mito", "Brightfield", "HighZBF", "LowZBF"]
SEEDS = range(10)
MAIN_SEED = 0


def label(run: str) -> str:
    return RUN_LABELS[run]


def color(run: str, alpha: float = 1.0) -> str:
    return ns.rgba(RUN_RGB[run], alpha)


def out_dir(run: str, design: str | None = None, seed: int | None = None) -> Path:
    """The authors' OUT folder of one run (seed_<n>/ for seeds other than MAIN_SEED).

    Their code reads experiment-metadata.tsv from OUT, so it is copied in."""
    path = THREE_WAY / "original_full" if run == FULL else THREE_WAY / design / run
    if seed is not None and seed != MAIN_SEED:
        path = path / f"seed_{seed}"
    (path / "output" / "for_paper").mkdir(parents=True, exist_ok=True)
    meta = path / "output" / "experiment-metadata.tsv"
    if not meta.exists():
        shutil.copyfile(A3_OUT / "output" / "experiment-metadata.tsv", meta)
    return path


# ------------------------------------------------------------------ inputs


def subset_wells(design: str) -> pd.DataFrame:
    """Plate and well of every test well of a design (both cell lines), from the split manifest."""
    man = pd.read_csv(MANIFEST, usecols=["split_id", "barcode", "well", "role"])
    man = man[man["split_id"].str.startswith(design) & man["role"].str.startswith("test")]
    return (man[["barcode", "well"]].drop_duplicates()
            .rename(columns={"barcode": "Metadata_Plate", "well": "Metadata_Well"}).reset_index(drop=True))


def subset_file(run: str, design: str, plate: str, filetype: str) -> Path:
    """PROFILING output of a plate: batch-level files sit in the batch folder, the rest in <plate>/."""
    folder = PROFILES / run / f"{BATCH}_{design}"
    path = folder / f"{plate}_{filetype}"
    return path if path.exists() else folder / plate / f"{plate}_{filetype}"


def make_loader(run: str, design: str | None, features: list[str] | None = None,
                subset_filetype: str | None = None):
    """Replacement for the authors' `utils.load_data(exp, plate, filetype)` reading one run.

    features: keep only these feature columns. subset_filetype: file the subsets read instead
    (Fig 2 uses normalized_negcon, which still has every feature)."""
    wells = subset_wells(design) if run == FULL_WELLS else None

    def load_data(exp, plate, filetype):
        if run in (FULL, FULL_WELLS):
            files = glob.glob(os.path.join(str(PUBLISHED), f"{exp}", f"{plate}", f"*_{filetype}"))
            df = pd.concat(pd.read_csv(_, low_memory=False) for _ in files)
            if wells is not None:
                df = df.merge(wells, on=["Metadata_Plate", "Metadata_Well"], how="inner")
        else:
            df = pd.read_csv(subset_file(run, design, plate, subset_filetype or filetype), low_memory=False)
        if features is not None:
            df = df[[c for c in df.columns if c.startswith("Metadata_")] + list(features)]
        return df

    return load_data


@functools.lru_cache(maxsize=None)
def analysis_features() -> tuple[str, ...]:
    """The published features both subsets measure and that are finite in every subset well (598)."""
    return tuple(umap_features()[0])


def analysis_options(run: str) -> dict:
    """Loader options of the mAP and similarity analyses (deviation D-00-1, docs/downstream_deviations.md).

    Original (full) reads the published selection unchanged (904 features). The other series read
    one shared list, the published features both subsets measure (`analysis_features`), from the
    subsets' normalized_negcon profiles, instead of each subset's own feature selection."""
    if run == FULL:
        return {}
    return {"features": list(analysis_features()), "subset_filetype": "normalized_negcon.csv.gz"}


@contextlib.contextmanager
def use_run(utils, run: str, design: str | None, **loader_options):
    """Point the authors' `utils.load_data` at one run's profiles for the duration of a block.

    Without loader options the run reads its analysis feature list (`analysis_options`)."""
    original = utils.load_data
    utils.load_data = make_loader(run, design, **(loader_options or analysis_options(run)))
    try:
        yield
    finally:
        utils.load_data = original


def inputs_summary(design: str) -> pd.DataFrame:
    """Plates, wells and features per run, and the design's wells a run lacks (no cells left)."""
    plates = sorted(set(subset_wells(design)["Metadata_Plate"]))
    planned = subset_wells(design)
    rows = []
    for run in RUNS:
        load = make_loader(run, design, **analysis_options(run))
        frames = [load(BATCH, p, FILETYPE) for p in plates]
        df = pd.concat(frames, ignore_index=True)
        have = df[["Metadata_Plate", "Metadata_Well"]]
        missing = planned.merge(have, how="left", indicator=True).query("_merge=='left_only'")
        rows.append({"run": label(run), "plates": df["Metadata_Plate"].nunique(), "wells": len(df),
                     "negcon wells": int((df["Metadata_control_type"] == "negcon").sum()),
                     "features": sum(not c.startswith("Metadata_") for c in df.columns),
                     "design wells missing": ", ".join(missing["Metadata_Plate"] + " " + missing["Metadata_Well"])
                     if run != FULL else ""})
    return pd.DataFrame(rows)


def seed_tables(name: str, design: str, runs=(FULL_WELLS, SUBSET, PREDICTED), seeds=SEEDS) -> pd.DataFrame:
    """An output table of the authors (e.g. 'cellprofiler_replicability_fr') for every seed and run."""
    frames = []
    for run in runs:
        for seed in seeds:
            path = out_dir(run, design, seed) / "output" / f"{name}.csv"
            if path.exists():
                df = read_csv_or_empty(path)
                if len(df):
                    frames.append(df.assign(run=run, seed=seed))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@contextlib.contextmanager
def quiet():
    """Silence the progress bars and 'Computing ...' lines of the extra seed runs."""
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


# ------------------------------------------------------------------ randomness


def _seeded_compute_null_dists(seed):
    """copairs 880f22a `compute_null_dists` passing `seed` to `random_ap` (the authors' run: None)."""
    import copairs.compute_np as backend

    def compute_null_dists(rel_k_list, null_size):
        num_pos_list = rel_k_list.apply(np.sum)
        num_neg_list = rel_k_list.apply(np.size) - num_pos_list
        null_confs = []
        for num_pos, num_neg in zip(num_pos_list, num_neg_list):
            null_confs.append((null_size, num_pos, num_neg, seed))
        with Pool(processes=backend.NUM_PROC) as pool:
            null_dists = np.stack(pool.starmap(backend.random_ap, null_confs))
        return null_dists

    return compute_null_dists


@contextlib.contextmanager
def seeded_nulls(seed: int):
    """Fix the seed of the copairs null distribution (the same seed for every series)."""
    import copairs.compute_np as backend

    original = backend.compute_null_dists
    backend.compute_null_dists = _seeded_compute_null_dists(seed)
    try:
        yield
    finally:
        backend.compute_null_dists = original


@contextlib.contextmanager
def record_replicability_calls(utils, calls: list):
    """Record replicate-retrieval `run_pipeline` inputs to repeat that step with other seeds."""
    original = utils.run_pipeline

    def recording(*args, **kwargs):
        if list(args[4]) == ["Metadata_Plate"]:
            calls.append((args, kwargs))
        return original(*args, **kwargs)

    utils.run_pipeline = recording
    try:
        yield
    finally:
        utils.run_pipeline = original


@contextlib.contextmanager
def skip_empty_matching(utils, skipped: list):
    """Skip matching steps with no positive or no negative pair instead of stopping the loop.

    copairs raises on such steps, which only occur in the small subsets; skipped steps add nothing
    to the tables and are listed in `skipped`. Steps with pairs run unchanged."""
    run_pipeline = utils.run_pipeline
    adders = {n: getattr(utils, n) for n in ("create_matching_df", "create_gene_compound_matching_df")}

    def guarded_run(*args, **kwargs):
        try:
            return run_pipeline(*args, **kwargs)
        except ValueError as err:
            reasons = {"dict_pairs empty": "no positive pair",
                       "need at least one array to concatenate": "no negative pair"}
            reason = next((r for msg, r in reasons.items() if msg in str(err)), None)
            if reason is None or list(args[4]) == ["Metadata_Plate"]:
                raise
            skipped.append({"step": f"pos_sameby={args[2]} pos_diffby={args[3]}", "n_profiles": len(args[0]),
                            "reason": reason})
            return None

    def guarded_adder(name):
        def add(map_df, fr_df, result, *rest):
            if result is None:
                skipped[-1]["group"] = " / ".join(str(r) for r in rest[2:])
                if "Description" not in map_df.columns:
                    map_df = pd.DataFrame(columns=["Description"])
                return map_df, fr_df
            return adders[name](map_df, fr_df, result, *rest)
        return add

    utils.run_pipeline = guarded_run
    for n in adders:
        setattr(utils, n, guarded_adder(n))
    try:
        yield
    finally:
        utils.run_pipeline = run_pipeline
        for n, f in adders.items():
            setattr(utils, n, f)


def plate_annotation() -> pd.DataFrame:
    exp = pd.read_csv(A3_OUT / "output" / "experiment-metadata.tsv", sep="\t").query("Batch==@BATCH")
    return exp.set_index("Assay_Plate_Barcode")[["Perturbation", "Cell_type", "Time"]]


def replicability_spread_from_calls(utils, calls, seeds=SEEDS) -> pd.DataFrame:
    """Replicate-retrieval fraction retrieved per seed (the steps of `create_replicability_df`)."""
    plates = plate_annotation()
    rows = []
    for args, kwargs in calls:
        meta = args[0]
        plate = meta["Metadata_Plate"].iloc[0]
        modality, cell, time = plates.loc[plate]
        for seed in seeds:
            with seeded_nulls(seed):
                result = utils.run_pipeline(*args, **kwargs)
            result = result.query("Metadata_negcon==0").reset_index(drop=True)
            agg = utils.calculate_mAP(result, args[2], 0.05)
            rows.append({"Modality": modality, "Cell": cell, "time": utils.time_point(modality, time),
                         "seed": seed, "fr": utils.calculate_fraction_retrieved(agg)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ feature selection check


def kept(run: str, design: str, plate: str = "BR00116991") -> list[str]:
    if run == FULL:
        path = PUBLISHED / BATCH / plate / f"{plate}_{FILETYPE}"
    else:
        path = subset_file(run, design, plate, FILETYPE)
    return [c for c in pd.read_csv(path, nrows=0).columns if not c.startswith("Metadata_")]


def measurable(design: str, plate: str = "BR00116991") -> list[str]:
    """Features both subset series measure before selection (normalized_negcon columns)."""
    sets = []
    for run in (SUBSET, PREDICTED):
        cols = pd.read_csv(subset_file(run, design, plate, "normalized_negcon.csv.gz"), nrows=0).columns
        sets.append({c for c in cols if not c.startswith("Metadata_")})
    return sorted(set.intersection(*sets))


def dropped(run: str, design: str) -> pd.DataFrame:
    """Which rule removed each feature (PROFILING's batch-level *_dropped.csv)."""
    return pd.read_csv(PROFILES / run / f"{BATCH}_{design}" / f"{BATCH}_{design}_feature_select_negcon_batch_dropped.csv")


def same_features_on_all_plates(run: str, design: str) -> bool:
    """Batch-level selection: every plate's file must have the same features."""
    first = None
    for plate in sorted(set(subset_wells(design)["Metadata_Plate"])):
        cols = kept(run, design, plate)
        if first is None:
            first = cols
        elif cols != first:
            return False
    return True


def feature_selection_tables(design: str):
    kept_lists = {s: kept(s, design) for s in SERIES_ORDER}
    drops = {s: dropped(s, design) for s in (SUBSET, PREDICTED)}
    return compare(kept_lists, measurable=measurable(design), dropped=drops, channels=CHANNELS)


# ------------------------------------------------------------------ cell counts


def subset_cell_counts(design: str) -> pd.DataFrame:
    """Cells per well in both subset series, as measured and scaled x 9/2 (plan D3)."""
    plates = plate_annotation()
    frames = []
    for run in (SUBSET, PREDICTED):
        for plate in sorted(set(subset_wells(design)["Metadata_Plate"])):
            df = pd.read_csv(subset_file(run, design, plate, FILETYPE),
                             usecols=["Metadata_Plate", "Metadata_Well", "Metadata_Object_Count",
                                      "Metadata_control_type"])
            frames.append(df.assign(series=run))
    df = pd.concat(frames, ignore_index=True).rename(columns={"Metadata_Object_Count": "cells"})
    df["Modality"] = df["Metadata_Plate"].map(plates["Perturbation"])
    df["Cell"] = df["Metadata_Plate"].map(plates["Cell_type"])
    df["cells_scaled"] = df["cells"] * FIELDS["full"] / FIELDS["subset"]
    return df


def backend_check(design: str) -> pd.DataFrame:
    """BR00116991 (only plate with published per-cell data): cells per well, all 9 fields vs
    fields 3+7 (and x 9/2) vs both subsets."""
    sites = pd.read_csv(BACKEND_SITES)
    full = sites.groupby("Metadata_Well")["Count_Cells"].agg(cells_9_fields="sum", n_fields="size")
    two = sites[sites["Metadata_Site"].isin(SUBSET_SITES)].groupby("Metadata_Well")["Count_Cells"].sum()
    full["published_sites_3_7"] = two
    full["published_sites_3_7_x4.5"] = two * FIELDS["full"] / FIELDS["subset"]
    counts = subset_cell_counts(design).query("Metadata_Plate=='BR00116991'")
    wide = counts.pivot(index="Metadata_Well", columns="series", values="cells")
    out = full.join(wide, how="inner").reset_index()
    return out


# ------------------------------------------------------------------ results


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    """The authors write an empty table (no columns) when a step had no result; read it as empty."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_tables(name: str, design: str, runs=RUNS) -> pd.DataFrame:
    """One of the authors' output tables (e.g. 'cellprofiler_replicability_map') for every run."""
    frames = []
    for run in runs:
        path = out_dir(run, design) / "output" / f"{name}.csv"
        if path.exists():
            df = read_csv_or_empty(path)
            if len(df):
                frames.append(df.assign(run=run))
    df = pd.concat(frames, ignore_index=True)
    df["run"] = pd.Categorical(df["run"], RUNS, ordered=True)
    return df


def subset_samples(design: str) -> set[str]:
    """broad_sample IDs (compounds, guides, ORFs) present in the subset design."""
    man = pd.read_csv(MANIFEST, usecols=["split_id", "role", "broad_sample"])
    man = man[man["split_id"].str.startswith(design) & man["role"].str.startswith("test")]
    return set(man["broad_sample"].dropna())


def subset_genes(design: str) -> set[str]:
    """Genes of the CRISPR guides and ORFs in the subset design."""
    man = pd.read_csv(MANIFEST, usecols=["split_id", "role", "gene"])
    man = man[man["split_id"].str.startswith(design) & man["role"].str.startswith("test")]
    return set(man["gene"].dropna())


def restrict_to_subset_reagents(df: pd.DataFrame, design: str, column="Metadata_broad_sample") -> pd.DataFrame:
    """Original (full) rows of the subset's reagents (matching tables: the subset's genes) as run
    'original_full_subset_reagents'; other runs unchanged."""
    keep = subset_genes(design) if column == "Metadata_matching_target" else subset_samples(design)
    full = df[(df["run"] == FULL) & df[column].isin(keep)].assign(run="original_full_subset_reagents")
    return pd.concat([full, df[df["run"] != FULL]], ignore_index=True)


def fraction_table(fr: pd.DataFrame, keys, spread: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fraction retrieved (in %) per group and run; with the min-max over seeds 0-9 if given."""
    t = fr.assign(fr=lambda d: (100 * d["fr"].astype(float)).round(1))
    wide = t.pivot_table(index=keys, columns="run", values="fr", observed=True)
    wide.columns = [str(c) for c in wide.columns]
    if spread is not None:
        rng = spread.groupby(keys + ["run"], observed=True)["fr"].agg(["min", "max"]).mul(100).round(1)
        rng["range"] = rng["min"].astype(str) + "-" + rng["max"].astype(str)
        rng = rng["range"].unstack("run")
        order = [r for r in RUNS if r in wide.columns]
        wide = pd.concat({"% retrieved (seed 0)": wide[order],
                          "range seeds 0-9": rng.reindex(columns=order)}, axis=1)
    wide = wide.rename(columns=lambda c: RUN_LABELS.get(c, c), level=-1)
    return wide


RESTRICTED = "original_full_subset_reagents"
SUMMARY_ORDER = [FULL, RESTRICTED, FULL_WELLS, SUBSET, PREDICTED]
SUMMARY_LABELS = {**RUN_LABELS, RESTRICTED: "Original (full), subset reagents"}


def summary_long(df: pd.DataFrame, keys: list[str], design: str, column="Metadata_broad_sample",
                 spread: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per group and series (incl. subset reagents): n, median mAP, % retrieved, seed range."""
    both = pd.concat([df, restrict_to_subset_reagents(df, design, column).query("run==@RESTRICTED")],
                     ignore_index=True)
    both["run"] = pd.Categorical(both["run"].astype(str), SUMMARY_ORDER, ordered=True)
    out = both.groupby(keys + ["run"], observed=True).agg(
        n=("mean_average_precision", "size"),
        median_mAP=("mean_average_precision", lambda x: round(x.median(), 3)),
        pct_retrieved=("above_q_threshold", lambda x: round(100 * x.mean(), 1)))
    if spread is not None:
        rng = spread.groupby(keys + ["run"], observed=True)["fr"].agg(["min", "max"]).mul(100).round(1)
        rng.index = rng.index.set_levels(rng.index.levels[-1].astype(str), level=-1)
        out = out.reset_index().merge(
            (rng["min"].astype(str) + "-" + rng["max"].astype(str)).rename("range_seeds_0_9").reset_index(),
            on=keys + ["run"], how="left").set_index(keys + ["run"])
    out = out.reset_index()
    out["run"] = out["run"].map(lambda r: SUMMARY_LABELS[str(r)])
    return out.rename(columns={"run": "series", "median_mAP": "median mAP", "pct_retrieved": "% retrieved",
                               "range_seeds_0_9": "% retrieved, seeds 0-9"}).set_index(keys + ["series"])


# ------------------------------------------------------------------ figures


def box_figure(df: pd.DataFrame, y: str, x: str, x_order, facet_row: str, row_order, facet_col: str,
               col_order, title: str, y_title: str, runs=RUNS, height_mm=120, width_mm=180,
               y_range=(-0.02, 1.02), marker_size=1.8, points="all"):
    """The authors' box layout (x = perturbation, rows x columns of facets), boxes coloured by run."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=len(row_order), cols=len(col_order), shared_xaxes=True, shared_yaxes=True,
                        vertical_spacing=0.09, horizontal_spacing=0.04,
                        column_titles=[str(c) for c in col_order], row_titles=[str(r) for r in row_order])
    shown = set()  # legend entry at a run's first non-empty box
    for r, rv in enumerate(row_order, start=1):
        for c, cv in enumerate(col_order, start=1):
            for run in runs:
                d = df[(df["run"] == run) & (df[facet_row] == rv) & (df[facet_col] == cv)]
                first = run not in shown and len(d) > 0
                shown.update([run] if first else [])
                fig.add_trace(go.Box(
                    x=d[x], y=d[y], name=label(run), legendgroup=run, showlegend=first,
                    marker=dict(color=color(run), size=marker_size), line=dict(color=color(run), width=ns.LINE_PT),
                    fillcolor=color(run, 0.35), boxpoints=points, jitter=0.4 if points == "all" else 0, pointpos=0,
                ), row=r, col=c)
    fig.update_layout(boxmode="group", boxgap=0.25, boxgroupgap=0.08, title=title,
                      width=ns.mm(width_mm), height=ns.mm(height_mm),
                      margin=dict(l=ns.mm(12), r=ns.mm(6), t=ns.mm(10), b=ns.mm(20)))
    fig.update_xaxes(categoryorder="array", categoryarray=list(x_order))
    fig.update_yaxes(range=list(y_range) if y_range else None)
    for r in range(1, len(row_order) + 1):
        fig.update_yaxes(title=y_title, row=r, col=1)
    ns.legend_below(fig, below_mm=8, height_mm=height_mm)
    return ns.apply(fig)


def violin_figure(df: pd.DataFrame, y: str, facet_row: str, row_order, facet_col: str, col_order,
                  title: str, y_title: str, thresholds: pd.DataFrame | None = None, runs=RUNS[:1] + RUNS[2:],
                  height_mm=110, width_mm=120, marker_size=1.6, y_range=None, points="all"):
    """Fig 5 layout: violins per run; dashed ticks = 5th / 95th percentile of each run's null."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=len(row_order), cols=len(col_order), shared_yaxes=True, shared_xaxes=True,
                        vertical_spacing=0.08, horizontal_spacing=0.05,
                        column_titles=[str(c) for c in col_order], row_titles=[str(r) for r in row_order])
    for r, rv in enumerate(row_order, start=1):
        for c, cv in enumerate(col_order, start=1):
            for k, run in enumerate(runs):
                d = df[(df["run"] == run) & (df[facet_row] == rv) & (df[facet_col] == cv)]
                fig.add_trace(go.Violin(
                    x=[label(run)] * len(d), y=d[y], name=label(run), legendgroup=run,
                    showlegend=(r == 1 and c == 1), line=dict(color=color(run), width=ns.LINE_PT),
                    fillcolor=color(run, 0.35), box=dict(visible=True, line=dict(width=ns.LINE_PT)),
                    points=points, pointpos=0, jitter=0.5 if points == "all" else 0, marker=dict(size=marker_size, color=color(run)),
                    spanmode="hard", scalemode="width"), row=r, col=c)
                if thresholds is not None:
                    t = thresholds[(thresholds["run"] == run) & (thresholds[facet_row] == rv)
                                   & (thresholds[facet_col] == cv)]
                    for _, row in t.iterrows():
                        for q in ("fifth_percentile", "ninetyfifth_percentile"):
                            fig.add_shape(type="line", x0=k - 0.42, x1=k + 0.42, y0=row[q], y1=row[q],
                                          line=dict(color="black", width=ns.LINE_PT, dash="2px,2px"),
                                          row=r, col=c)
            fig.add_hline(y=0, line=dict(color="grey", width=ns.LINE_PT / 2), row=r, col=c)
    fig.update_layout(title=title, width=ns.mm(width_mm), height=ns.mm(height_mm),
                      margin=dict(l=ns.mm(12), r=ns.mm(6), t=ns.mm(10), b=ns.mm(14)))
    fig.update_xaxes(showticklabels=False, ticks="", categoryorder="array", categoryarray=[label(r) for r in runs])
    if y_range:
        fig.update_yaxes(range=list(y_range))
    for r in range(1, len(row_order) + 1):
        fig.update_yaxes(title=y_title, row=r, col=1)
    ns.legend_below(fig, below_mm=3, height_mm=height_mm)
    fig = ns.apply(fig)
    fig.update_xaxes(showticklabels=False, ticks="")
    return fig


# ------------------------------------------------------------------ UMAP (Fig 2)


def nonfinite_features(features: list[str]) -> pd.DataFrame:
    """Features blank or infinite in any subset well, with the number of plates affected.

    mad_robustize gives +-inf when a feature is constant over a plate's 8 negcon wells (MAD = 0)."""
    rows = []
    for design in DESIGNS:
        for run in (SUBSET, PREDICTED):
            for plate in sorted(set(subset_wells(design)["Metadata_Plate"])):
                x = pd.read_csv(subset_file(run, design, plate, "normalized_negcon.csv.gz"), usecols=features)
                for f in x.columns[(~np.isfinite(x)).any()]:
                    rows.append({"feature": f, "design": design, "run": run, "plate": plate})
    df = pd.DataFrame(rows, columns=["feature", "design", "run", "plate"])
    return df.groupby(["feature", "design", "run"]).size().rename("plates").reset_index()


def umap_features() -> tuple[list[str], pd.DataFrame]:
    """Published features measured and finite in every subset well; and those left out."""
    published = kept(FULL, DESIGNS[0])
    both = set(measurable(DESIGNS[0])) & set(measurable(DESIGNS[1]))
    candidates = [f for f in published if f in both]
    bad = nonfinite_features(candidates)
    return [f for f in candidates if f not in set(bad["feature"])], bad


def umap_offsets(embedded: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Median distance from each subset well to the same well of Original (full) in the map, and
    the median distance between two random Original (full) wells (scale)."""
    full = embedded[FULL].set_index(["Plate", "Well"])[["umap 1", "umap 2"]]
    rows = []
    for run in (SUBSET, PREDICTED):
        d = embedded[run].set_index(["Plate", "Well"])[["umap 1", "umap 2"]].join(full, rsuffix=" full", how="inner")
        dist = np.hypot(d["umap 1"] - d["umap 1 full"], d["umap 2"] - d["umap 2 full"])
        rows.append({"run": run, "n_wells": len(d), "median_distance": float(dist.median())})
    xy = full.values
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(xy), 20000), rng.integers(0, len(xy), 20000)
    scale = float(np.median(np.hypot(*(xy[i] - xy[j]).T)))
    return pd.DataFrame(rows).assign(median_distance_random_pair_full=scale)


def umap_figure(embedded: dict[str, pd.DataFrame], title: str, palette: dict[str, str]):
    """Fig 2 layout, one panel per series over a faint Original (full) background."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    def hex8(h):  # the authors' seaborn colours are #RRGGBBAA; plotly 5.11 wants rgba()
        h = h.lstrip("#")
        a = int(h[6:8], 16) / 255 if len(h) == 8 else 1.0
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a:.2f})"

    palette = {k: hex8(v) for k, v in palette.items()}
    full = embedded[FULL]
    fig = make_subplots(rows=1, cols=3, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[label(r) for r in SERIES_ORDER])
    symbols = {"compound": "circle", "crispr": "x"}
    for c, run in enumerate(SERIES_ORDER, start=1):
        d = embedded[run]
        if run != FULL:
            fig.add_trace(go.Scattergl(x=full["umap 1"], y=full["umap 2"], mode="markers", showlegend=False,
                                       marker=dict(size=2, color="rgba(0,0,0,0.04)"), hoverinfo="skip"), row=1, col=c)
        for target, rgba_ in palette.items():
            for modality, symbol in symbols.items():
                p = d[(d["Target"] == target) & (d["Modality"] == modality)]
                if p.empty:
                    continue
                other = target == "other targets"
                if other and run != FULL:  # the subset's own wells must stand out from the grey background
                    rgba_ = "rgba(0,0,0,0.55)"
                fig.add_trace(go.Scattergl(
                    x=p["umap 1"], y=p["umap 2"], mode="markers", name=f"{target}, {modality}",
                    legendgroup=f"{target}{modality}", showlegend=c == 1,
                    marker=dict(size=2.5 if other else 5, color=rgba_, symbol=symbol,
                                line=dict(width=0.6 if symbol == "x" else 0, color=rgba_)),
                    hovertext=p["Gene"]), row=1, col=c)
    fig.update_layout(title=title, width=ns.mm(180), height=ns.mm(80),
                      margin=dict(l=ns.mm(10), r=ns.mm(2), t=ns.mm(10), b=ns.mm(24)))
    fig.update_xaxes(title="umap 1")
    fig.update_yaxes(title="umap 2", col=1)
    ns.legend_below(fig, below_mm=9, height_mm=80)
    return ns.apply(fig)


# ------------------------------------------------------------------ key figures


def figure_source(name: str, design: str, runs=RUNS) -> pd.DataFrame:
    """A for_paper source table (e.g. 'Figure_4a_source') of every run, as the 3way notebooks saved it."""
    frames = [pd.read_csv(out_dir(run, design) / "output" / "for_paper" / f"{name}.csv").assign(run=run) for run in runs]
    df = pd.concat(frames, ignore_index=True)
    df["run"] = pd.Categorical(df["run"], RUNS, ordered=True)
    return df


def fig5b_thresholds(utils, design: str = "gene_subset") -> pd.DataFrame:
    """5th / 95th percentile of each run's Fig 5b null, computed once with the authors' cells and cached."""
    path = THREE_WAY / design / "fig5b_thresholds.csv"
    if path.exists():
        return pd.read_csv(path)
    from build_3way_notebooks import authors_function

    scope = {"pd": pd, "np": np, "utils": utils, "REPO": str(AUTHORS)}
    exec(authors_function("thresholds", "4.visualize-similarities.ipynb", [5, 6, 7, 10, 12], "threshold_percent"), scope)
    frames = []
    for run in RUNS:
        with use_run(utils, run, design), quiet():
            frames.append(scope["thresholds"](str(out_dir(run, design))).assign(run=run))
    df = pd.concat(frames, ignore_index=True).rename(columns={"cell": "Cell", "genetic_perturbation": "Genetic_Perturbation"})
    df.to_csv(path, index=False)
    return df
