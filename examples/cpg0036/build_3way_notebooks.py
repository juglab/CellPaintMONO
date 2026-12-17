"""Write the cpg0036 three-way notebooks (any Python, no dependencies).

    python examples/cpg0036/build_3way_notebooks.py           # write all notebooks, no outputs
    python examples/cpg0036/build_3way_notebooks.py --notes   # refresh markdown only, keep outputs
    python examples/cpg0036/build_3way_notebooks.py --key     # write only key_figures.ipynb

Each is the authors' notebook (EU-OS_bioactives @ 3e2c351) looped over the series; every change
carries a `# CellPaintMONO:` comment. Run in env cpm-cpg0036, in the NOTEBOOKS order (the last two
read files written by the feature-selection notebooks).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text, key=None):
    cell = {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}
    if key:
        cell["metadata"]["note"] = key
    return cell


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def note(key):
    """Summary cell under a figure or table, from NOTES."""
    return md(NOTES.get(key, "*(summary to be written after the run)*"), key=key)


SERIES_MD = '''
**Series** (colours from the 2026_10_27 figure style):

| Series | Profiles |
|---|---|
| Original (full), green | the published per-well profiles (Zenodo 14776021 `results/2024-08-05_*_norm.csv`): 7 plates (B1001–B1007) x 4 replicates (+ reference plates), all 2,464 compounds, up to 9 fields per well |
| Original (full), B1001 wells, green dotted / open | the same published rows, but only plate B1001 and only the wells both subsets have (like with like: same wells, same compounds; differences to the subsets then come from the images, the fields imaged and our CellProfiler + profiling, not from the plates or compounds). At IMTM the published B1001 R4 and B1007 R4 rows are swapped (plates swapped in the lab, Gallery README); here B1001 R4 takes the published B1007 R4 measurements of the same well (deviation D-36-1, `docs/downstream_deviations.md`, 2026-12-16) |
| Original (subset), orange | our CellProfiler + profiling of the raw images of plate B1001 (R1–R4), fields 2, 4, 6, 8 of 9, 56 wells per plate (38–40 compounds, 12 DMSO, 2 tetrandrine, 2 nocodazole) |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields |

Subset files: `/project/cell_paint_mono/downstream_reproduction/cpg0036/three_way/<series>/results/2026-12-14_<SITE>_<line>_{raw,norm}.csv`,
made with the authors' own `1_Collect` and `2_Normalization` code (`profiling/prepare_figure_inputs.py`).
Each series' file is found with the authors' own pick (newest `*[0-9]_<SITE>_<line>_norm.csv` in the series' `results/`
folder; each folder holds one match per pattern).
'''

SETUP_IMPORTS = '''
# CellPaintMONO: three-way helpers (series, the authors' file pick, feature rules, seeds, UMAP projection, figures)
import sys, random
from pathlib import Path
_here = Path.cwd()
while not (_here / "three_way_cpg0036.py").exists() and _here != _here.parent:
    _here = _here.parent
sys.path.insert(0, str(_here))
import three_way_cpg0036 as tw
from three_way_cpg0036 import UTIL, SERIES, FULL, FULL_B1001, SUBSET, PREDICTED, label
from cellpaintmono.plotting import figure_style as ns
import numpy as np
import plotly.io as pio
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)  # pandas DataFrame.append in UTIL
pio.renderers.default = "notebook_connected"
pd.set_option("display.max_rows", 200, "display.max_columns", 30, "display.max_colwidth", 70, "display.width", 200)
print("fixed seed:", tw.SEED, "| seed spread over:", list(tw.SEEDS))
'''

SEED_MD = '''
**Randomness.** The authors' `utility_functions` draws its null distributions with Python's
`random` without a seed, so every run gives slightly different percentages. Here
`random.seed(tw.SEED)` (seed 0) is set right before each such call, the same for every series,
and the null is redrawn for seeds 0–9 (`tw.replicating_spread` / `tw.pairing_spread`). For the
seed spread only, the null is drawn by `tw.null_replicating_fast` / `tw.null_pairing_fast`: the same
`random.choices` calls and the same numpy correlations as the authors' functions, without their
per-draw pandas copies (the authors' version needs ~15 min per seed on the full data). The
seed-0 line under each table checks that this gives the authors' own seed-0 result. A difference
between series smaller than the seed range is not a difference.
'''


# ====================================================================== CellNumber


def cellnumber_notebook():
    return [
        md('''
# cpg0036 — Cell number per well, three-way (Fig 3A, Fig 3B, Table 1 median / MAD, Fig S1)

The authors' `CellNumber.ipynb` (Wolff et al. 2025), run on the series instead of the published
files only. Analysis (median, MAD, the cell-count columns, the pairwise correlation) is the
authors' code, unchanged; the seaborn figures are redrawn with the series side by side in the
2026_10_27 Nature Methods style (plotly, 7 pt).

**Cell counts in two versions (decision D3).** A subset well has 4 of the 9 fields, so it holds about
4/9 of the cells of a published well. Every count is shown as measured, and with the subsets
scaled to a whole well (x 9/4). Original (full) is never scaled.
'''),
        md(SERIES_MD),
        code('''
from datetime import date
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
''' + SETUP_IMPORTS),
        md('''
## 1. Inputs (the authors' cells 3–7, once per series)

Original (full), B1001 wells is cut from the Original (full) file just read.
'''),
        code('''
norm = {}
for series in [FULL, SUBSET, PREDICTED]:
    input_path = tw.INPUT_PATH[series]  # CellPaintMONO: one results/ folder per series
    for dataset in tw.DATASETS:
        # data_HepG2_Norm = pd.read_csv(input_path + "2023-04-11_Bioactives_HepG2_norm.csv")
        Norm_file_name = '/*[0-9]_' + dataset + '_norm.csv'
        Norm_path = glob.glob(input_path + Norm_file_name)

        ### gets latest file
        max_Norm = max(Norm_path, key=os.path.getctime)

        ### load file
        norm[series, dataset] = pd.read_csv(max_Norm)
        print(f"{label(series):20s} {dataset:13s} {max_Norm}  {norm[series, dataset].shape}")
for dataset in tw.DATASETS:
    norm[FULL_B1001, dataset] = tw.restrict_to_subset(norm[FULL, dataset], dataset)
wells = pd.DataFrame({label(s): [len(norm[s, d]) for d in tw.DATASETS] for s in SERIES}, index=tw.DATASETS)
wells
'''),
        md('''
## 2. Wells the subsets do not have

The subset design is the test FOV list (56 wells per plate x 4 replicates = 224 per data set; the
positive-control wells sit at different positions per site). A well is missing either because it
has no image in the subset, or because our cell filter (blank/infinite values + HBOS, as in the
paper's Methods) left no cell in it.
'''),
        code('''
missing = tw.missing_wells()
display(missing)
display(missing.groupby(["dataset", "reason"]).size().rename("wells (x series)").to_frame())
'''),
        note("missing"),
        md('''
## 3. Median and MAD of cells per well (Table 1; the authors' cells 22–26)

Over all wells of each data set, as the authors compute it. Original (full) over its ~10,700
wells (all plates); Original (full), B1001 wells over the same wells as the subsets.
'''),
        code('''
rows = []
for (series, dataset), df in norm.items():
    for scaled in (False, True):
        if scaled and series in (FULL, FULL_B1001):
            continue
        counts = df["Metadata_Object_Count"] * (tw.SCALE if scaled else 1)
        median = counts.median()                                   # authors' cell 22
        mad = np.median(np.abs(counts - median))
        rows.append({"dataset": dataset, "series": label(series) + (" x 9/4" if scaled else ""),
                     "wells": len(df), "median": round(median, 1), "MAD": round(mad, 1)})
table1 = pd.DataFrame(rows)
table1_wide = table1.pivot(index="series", columns="dataset", values="median")[tw.DATASETS]
order = [label(FULL), label(FULL_B1001), label(SUBSET), label(SUBSET) + " x 9/4", label(PREDICTED), label(PREDICTED) + " x 9/4"]
print("Median cells per well (paper Table 1: U2OS 691, FMP HepG2 863, IMTM 1,293, MEDINA 1,659, USC 1,455)")
display(table1_wide.reindex(order))
print("MAD (paper: 91, 180, 178, 347, 347)")
display(table1.pivot(index="series", columns="dataset", values="MAD")[tw.DATASETS].reindex(order))
'''),
        note("table1"),
        md('''
## 4. Fig 3A, three-way: cells per well

The authors' `sns.histplot(x="Metadata_Object_Count")` per data set (cell 27). The series have
very different numbers of wells (10,700 vs 220), so the y axis is the percent of each series'
wells, drawn as outlines. First as measured, then with the subsets scaled x 9/4.
'''),
        code('''
counts = []
for (series, dataset), df in norm.items():
    counts.append(df[["Metadata_EOS", "Metadata_Batch", "Metadata_Plate", "Metadata_Well", "Metadata_Object_Count"]]
                  .assign(series=series, dataset=dataset, cells=df["Metadata_Object_Count"]))
counts = pd.concat(counts, ignore_index=True)
scaled = counts.copy()
sub = scaled["series"].isin([SUBSET, PREDICTED])
scaled.loc[sub, "cells"] = scaled.loc[sub, "cells"] * tw.SCALE

xmax = 3500
fig3a = tw.cell_number_histograms(counts, "Cells per well (Fig 3A), as measured", xmax=xmax)
fig3a.update_layout(width=ns.mm(180), height=ns.mm(70)); fig3a.show()
fig3a_s = tw.cell_number_histograms(scaled, "Cells per well (Fig 3A), subsets scaled x 9/4 to a whole well", xmax=xmax)
fig3a_s.update_layout(width=ns.mm(180), height=ns.mm(70)); fig3a_s.show()
print("wells above", xmax, "cells (drawn in the last bin):",
      counts[counts.cells > xmax].groupby(["dataset", "series"]).size().to_dict())
'''),
        note("fig3a"),
        md('''
## 5. Fig 3B, three-way: cells per well of the control wells

The authors' control box plots (cells 28–33): DMSO, tetrandrine and nocodazole wells per data
set. FMP U2OS R1 has no positive-control wells in the subsets.
'''),
        code('''
fig3b = tw.control_boxes(counts, "Cells per well of the control wells (Fig 3B), as measured")
fig3b.update_layout(width=ns.mm(180), height=ns.mm(75)); fig3b.show()
fig3b_s = tw.control_boxes(scaled, "Cells per well of the control wells (Fig 3B), subsets scaled x 9/4")
fig3b_s.update_layout(width=ns.mm(180), height=ns.mm(75)); fig3b_s.show()

ctrl = scaled[scaled.Metadata_EOS.isin(["DMSO", "Tetrandrine", "Nocodazole"])]
ctrl_table = ctrl.groupby(["dataset", "Metadata_EOS", "series"])["cells"].agg(["count", "median"]).round(0)
ctrl_table = ctrl_table.unstack("series")
ctrl_table.columns = [f"{a}: {label(b)}" for a, b in ctrl_table.columns]
print("Median cells per control well (subsets x 9/4); count = number of wells")
display(ctrl_table[[f"median: {label(s)}" for s in SERIES] + [f"count: {label(s)}" for s in SERIES]])
'''),
        note("fig3b"),
        md('''
## 6. Same wells: subset count against the published count

Each subset well next to the published count of the very same well (plate B1001, same replicate
and position). With 4 of 9 fields the expected ratio is 4/9 = 0.44; scaled x 9/4 the points should
lie on the diagonal.
'''),
        code('''
pub = counts[counts.series == FULL_B1001][["dataset", "Metadata_Batch", "Metadata_Well", "cells"]].rename(columns={"cells": "published"})
same = counts[counts.series.isin([SUBSET, PREDICTED])].merge(pub, on=["dataset", "Metadata_Batch", "Metadata_Well"])
same["scaled"] = same["cells"] * tw.SCALE
figw = tw.per_well_scatter(same, "Cells per well: subset (x 9/4) vs the published count of the same well")
figw.update_layout(width=ns.mm(180), height=ns.mm(70)); figw.show()
agree = same.groupby(["dataset", "series"]).apply(lambda d: pd.Series({
    "wells": len(d), "Pearson r": d["cells"].corr(d["published"]),
    "median ratio subset / published": (d["cells"] / d["published"]).median()})).round(3).unstack("series")
agree.columns = [f"{a}: {label(b)}" for a, b in agree.columns]
agree
'''),
        note("perwell"),
        md('''
## 7. Fig S1 (b): cell number of the same well across the sites

The authors' cells 36–43: median cells per (compound, plate, well) per data set, joined across
the five data sets on compound, plate and well (inner join), then Pearson correlation between
data sets. Category (b): in the subsets only ~200 wells of one plate take part.
'''),
        code('''
columns_to_keep = ['Metadata_EOS', 'Metadata_Object_Count', 'Metadata_Plate', 'Metadata_Well', 'Metadata_Batch']
numerical_columns = ['FMP_U2OS', 'FMP_HepG2', 'IMTM_HepG2', 'MEDINA_HepG2', 'USC_HepG2']
pairs = []
for series in SERIES:
    df_merged = None
    for dataset in numerical_columns:
        cellnumber = norm[series, dataset][columns_to_keep]
        median_cellnumber = cellnumber.groupby(['Metadata_EOS', 'Metadata_Plate', 'Metadata_Well'])['Metadata_Object_Count'].median()
        median_cellnumber = median_cellnumber.reset_index().rename(columns={'Metadata_Object_Count': dataset})
        df_merged = median_cellnumber if df_merged is None else pd.merge(
            df_merged, median_cellnumber, on=['Metadata_EOS', 'Metadata_Plate', 'Metadata_Well'], how='inner')
    corr_matrix = df_merged[numerical_columns].corr()
    for i, a in enumerate(numerical_columns):
        for b in numerical_columns[i + 1:]:
            pairs.append({"pair": f"{a} vs {b}", "series": label(series), "r": round(corr_matrix.loc[a, b], 2),
                          "wells": len(df_merged)})
s1 = pd.DataFrame(pairs).pivot(index="pair", columns="series", values="r")[[label(s) for s in SERIES]]
print("wells in the join:", pd.DataFrame(pairs).groupby("series")["wells"].first().to_dict())
s1
'''),
        note("figs1"),
    ]


# ====================================================================== cross-site


def crosssite_notebook():
    return [
        md('''
# cpg0036 — Cross-site comparison, three-way (Fig 3E; percent pairing across sites, Fig 3D / S8A–F)

The authors' `Revision/CrossSiteComparison/cross_site_comparison.ipynb`, run on the series: the
four HepG2 sites combined, `UTIL.feature_reduction` (variance 0.1/0.1, outliers 100,
correlation 0.9), consensus per compound x plate x site, UMAP, then percent pairing between sites
before and after the activity / replicate filters. Analysis code unchanged (paths and the loop
over series only). The percent **matching** part (cells 56+, Fig S8G–L) cannot run: it needs
`2022-05-13_MOA_Broad.csv`, which was never deposited.
'''),
        md(SERIES_MD),
        md(SEED_MD),
        code('''
from datetime import date
import pandas as pd
import os
import glob
import pycytominer
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn2
''' + SETUP_IMPORTS),
        md('## 1. Load data (the authors\' cells 4–11, once per series)'),
        code('''
data_HepG2 = {}
for series in [FULL, SUBSET, PREDICTED]:
    input_path = tw.INPUT_PATH[series]  # CellPaintMONO: one results/ folder per series
    frames, frames_b1001 = [], []
    for site in tw.HEPG2_SITES:
        file_type = '/*[0-9]_' + site + '_HepG2_norm.csv'
        files = glob.glob(input_path + file_type)

        ### gets latest file
        max_file = max(files, key=os.path.getctime)

        ### load file
        data_Norm = pd.read_csv(max_file)
        print(f"{label(series):20s} {max_file}  {data_Norm.shape}")
        data_Norm['Metadata_Partner'] = data_Norm['Metadata_Partner'].replace('Bioactives', site)
        frames.append(data_Norm)
        if series == FULL:  # CellPaintMONO: like-with-like series
            frames_b1001.append(tw.restrict_to_subset(data_Norm, f"{site}_HepG2"))
    # Combine all HepG2 datastes
    data_HepG2[series] = pd.concat(frames)
    if series == FULL:
        data_HepG2[FULL_B1001] = pd.concat(frames_b1001)
for s in SERIES:
    print(label(s), data_HepG2[s].shape, data_HepG2[s]["Metadata_Partner"].value_counts().to_dict())
'''),
        md('''
## 2. Feature reduction and feature-selection comparison

`UTIL.feature_reduction` on each series' four sites combined (the authors' cell 12, printed
tables per series). Published (Original (full)): 2,977 -> 2,786 (variance) -> 1,819 (outliers) -> 492
(correlation). Then: which step removed each feature in each series (steps 1–3 repeated with the
same pycytominer calls; whatever survives them but is not kept was removed by the correlation
step), and how many features the series share.

Rules: `drop_na_columns` (missing values), `variance_threshold` (almost the same value in every
well), `drop_outliers` (a value beyond +-100 in some well), `correlation_threshold` (a near-copy,
Pearson r > 0.9, of another feature; one feature of each correlated group is kept, so a small
change in the data can swap which one survives).
'''),
        code('''
HepG2_reduced, kept, rules = {}, {}, {}
for series in SERIES:
    print(f"\\n========== {label(series)}")
    # Feature reduction
    print("Feature reduction with correlation threshold 0.9 and Outlier threshold 100")
    HepG2_reduced[series] = UTIL.feature_reduction(data_HepG2[series],
                                           variance_freq_cut=0.1,
                                           variance_unique_cut=0.1,
                                           outlier_cutoff=100,
                                           corr_threshold = 0.9,
                                           print_stats = True)
    kept[series] = UTIL.get_feature_vector(HepG2_reduced[series])
    rules[series] = tw.feature_rules(data_HepG2[series], kept[series])
'''),
        code('''
n_start = len(UTIL.get_feature_vector(data_HepG2[FULL]))
display(tw.rule_counts(rules, kept, n_start))
fs_counts, fs_features = tw.selection_comparison(kept, rules)
display(fs_counts)
out = tw.THREE_WAY / "feature_selection"; out.mkdir(exist_ok=True)
fs_features.to_csv(out / "cross_site_HepG2_features_differing.csv", index=False)
print("per-feature table (every feature not kept by all four series):", out / "cross_site_HepG2_features_differing.csv")
k_sub, k_pred = f"kept: {label(SUBSET)}", f"kept: {label(PREDICTED)}"
diff = fs_features[fs_features[k_sub] != fs_features[k_pred]]
print(f"\\nFeatures kept by only one of Original (subset) / MicroSplit (subset): {len(diff)}; "
      "rule that removed them in the other series:")
display(pd.concat([
    diff[diff[k_sub]][f"removed by: {label(PREDICTED)}"].value_counts().rename("kept only by Original (subset): removed in MicroSplit by"),
    diff[diff[k_pred]][f"removed by: {label(SUBSET)}"].value_counts().rename("kept only by MicroSplit (subset): removed in Original (subset) by"),
], axis=1).fillna(0).astype(int))
display(diff.head(40))
'''),
        note("cs_fs"),
        md('## 3. Consensus per compound x plate x site (the authors\' cell 14)'),
        code('''
HepG2_Norm_Reduced_Median = {}
for series in SERIES:
    # Consensus
    Features_HepG2_reduced = UTIL.get_feature_vector(HepG2_reduced[series])
    Features_HepG2_reduced.append("Metadata_Object_Count")

    HepG2_Norm_Reduced_Median[series] = pycytominer.consensus(
            profiles = HepG2_reduced[series], # A file or pandas DataFrame of profile data
            replicate_columns = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"],
            operation = "median", # (str) – The method used to form consensus profiles, defaults to “median”
            features = Features_HepG2_reduced, # (str, list) – The features to collapse, defaults to “infer”
    )
    print(label(series), HepG2_Norm_Reduced_Median[series].shape)
'''),
        md('''
## 4. Fig 3E, three-way: UMAP of the four HepG2 sites

The authors' `UTIL.UMAP_proj` (scaling, then UMAP with `init='random', random_state=0`) is fitted
on Original (full) only (decision D4); the other series are placed into that same map with
`.transform` (`tw.umap_fit_project`, the same steps, keeping the fitted map). To be placed in the
map, each series is described by the 492 features of Original (full): its own normalised profiles,
restricted to these features, and the authors' consensus (median per compound x plate x site).
Points are coloured by site with the paper's colours; grey = the Original (full) map behind.

**Features that blow up in a subset are left out (deviation D-36-2, `docs/downstream_deviations.md`,
2026-12-16).** With 12 DMSO wells of 4 fields, some features have no spread at all among a subset
plate's DMSO wells, so normalisation divides by almost zero and a few wells get values up to 1e21.
Each series' own feature reduction removes such features (the authors' outlier cut-off, ±100), but a
fixed list of 492 would let them in. So any of the 492 features with a value beyond ±100 in any well
of either subset is left out for **all** series here, and the map is fitted on the remaining
features; it can therefore differ slightly from the paper's 492-feature map.
'''),
        code('''
full_features_all = UTIL.get_feature_vector(HepG2_reduced[FULL])
# CellPaintMONO: leave out features beyond +-100 (the authors' outlier cut-off) in either subset (D-36-2)
blown = {}
for series in [SUBSET, PREDICTED]:
    for f in full_features_all:
        v = data_HepG2[series][f].abs()
        if v.max() > 100:
            blown.setdefault(f, {})[label(series)] = f"{int((v > 100).sum())} wells, max {v.max():.3g}"
full_features = [f for f in full_features_all if f not in blown]
print(f"{len(full_features)} of the {len(full_features_all)} features used; left out:")
display(pd.DataFrame(blown).T.fillna(""))
meta = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"]
in_full_space = {}
for series in [FULL_B1001, SUBSET, PREDICTED]:
    in_full_space[series] = pycytominer.consensus(
        profiles=data_HepG2[series][meta + ["Metadata_Object_Count"] + full_features],
        replicate_columns=meta, operation="median", features=full_features + ["Metadata_Object_Count"])
fit_table = HepG2_Norm_Reduced_Median[FULL].drop(columns=list(blown))
HepG2_UMAP_2D_Batch, placed = tw.umap_fit_project(fit_table, in_full_space)
HepG2_UMAP_2D_Batch.head()
'''),
        code('''
fig3e = tw.umap_panels(HepG2_UMAP_2D_Batch, {SUBSET: placed[SUBSET], PREDICTED: placed[PREDICTED]},
                       "UMAP of the HepG2 sites (Fig 3E): map fitted on Original (full), subsets placed in it")
fig3e.update_layout(width=ns.mm(180), height=ns.mm(72)); fig3e.show()
points = pd.concat([placed[s].assign(series=s) for s in [FULL_B1001, SUBSET, PREDICTED]], ignore_index=True)
fig3e_same = tw.umap_same_compounds(points, HepG2_UMAP_2D_Batch,
                                    "Same wells (plate B1001), per site, in the Original (full) map")
fig3e_same.update_layout(width=ns.mm(180), height=ns.mm(72)); fig3e_same.show()
'''),
        md('''
How close is each subset compound to the same compound in Original (full), B1001 wells?
Distance in the map (UMAP units; the whole map spans about 30), and Pearson correlation of the 492-feature
consensus profiles. Baseline: Original (full), B1001 wells placed in the map vs the fitted
Original (full) points of the same compounds (only the DMSO / control consensus differs a little,
as it uses fewer wells), i.e. how exact the placement itself is.
'''),
        code('''
key = ["Metadata_EOS", "Metadata_Partner"]
ref = placed[FULL_B1001].set_index(key)
ref_prof = in_full_space[FULL_B1001].set_index(key)[full_features]
fitted_b1001 = HepG2_UMAP_2D_Batch[HepG2_UMAP_2D_Batch.Metadata_Plate == tw.PLATE].set_index(key)
rows = []
for site in tw.HEPG2_SITES:
    common = ref.xs(site, level="Metadata_Partner").index.intersection(fitted_b1001.xs(site, level="Metadata_Partner").index)
    d = np.hypot(*(ref.xs(site, level="Metadata_Partner").loc[common, ["Axis 1", "Axis 2"]].values
                   - fitted_b1001.xs(site, level="Metadata_Partner").loc[common, ["Axis 1", "Axis 2"]].values).T)
    rows.append({"site": site, "series": "baseline: B1001 wells placed vs fitted", "compounds": len(common),
                 "median map distance": np.median(d), "median profile r": np.nan})
    for series in [SUBSET, PREDICTED]:
        p = placed[series].set_index(key).xs(site, level="Metadata_Partner")
        r_ = ref.xs(site, level="Metadata_Partner")
        common = p.index.intersection(r_.index)
        d = np.hypot(*(p.loc[common, ["Axis 1", "Axis 2"]].values - r_.loc[common, ["Axis 1", "Axis 2"]].values).T)
        prof = in_full_space[series].set_index(key).xs(site, level="Metadata_Partner").loc[common, full_features]
        refp = ref_prof.xs(site, level="Metadata_Partner").loc[common, full_features]
        r = [np.corrcoef(prof.loc[c].values.astype(float), refp.loc[c].values.astype(float))[0, 1] for c in common]
        rows.append({"site": site, "series": label(series), "compounds": len(common),
                     "median map distance": np.median(d), "median profile r": np.median(r)})
closeness = pd.DataFrame(rows).round(2)
closeness.pivot(index="site", columns="series", values=["median map distance", "median profile r"])
'''),
        note("fig3e"),
        md('''
## 5. Percent pairing across sites, before the filters (the authors' cells 19–28)

For every compound measured at two sites: the median correlation of its consensus profiles
between the two sites (signal), against random pairs of different compounds (null, 10,000
draws). Percent pairing = percent of compounds above the null's 95th percentile. The authors'
`compute_percent_pairing` below is theirs; only its matplotlib figure and file save are replaced by
the three-way figures. Published (authors' notebook output): 34.9 / 31.0 / 30.5 / 31.2 / 28.2 / 29.1.
'''),
        code('''
import numpy as np

def compute_percent_pairing(modality_1_df, modality_2_df, modality_1_perturbation, modality_2_perturbation):

    signal = UTIL.correlation_between_modalities(modality_1_df,
                                                 modality_2_df,
                                                 modality_1_perturbation,
                                                 modality_2_perturbation,
                                                 'Metadata_EOS',
                                                 'Metadata_EOS_mod',
                                                 "partner_site")

    null = UTIL.null_correlation_between_modalities(modality_1_df,
                                                    modality_2_df,
                                                    modality_1_perturbation,
                                                    modality_2_perturbation,
                                                    'Metadata_EOS',
                                                    'Metadata_EOS_mod',
                                                    10000,
                                                    "partner_site")

    prop_5_95, value_95 = UTIL.percent_score(null, signal, how='right')

    perc_95 = np.nanpercentile(null, 95)
    above_threshold = signal > perc_95

    description_string = modality_1_perturbation + ' vs. ' + modality_2_perturbation

    corr_df = pd.DataFrame()
    corr_df = corr_df.append({'Description': description_string,
                           'Pairing':signal,
                           'Null_Pairing':null,
                           'Percent_Pairing':'%.1f'%prop_5_95,
                           'Value_95':value_95}, ignore_index=True)

    print(corr_df[['Description', 'Percent_Pairing']].to_markdown(index=False))

    # CellPaintMONO: UTIL.distribution_plot + plt.savefig removed (display only; the three-way figures below replace them)

    return corr_df

SITE_PAIRS = [("FMP", "IMTM"), ("FMP", "MEDINA"), ("FMP", "USC"), ("IMTM", "MEDINA"), ("IMTM", "USC"), ("MEDINA", "USC")]
'''),
        code('''
# Restore the per-site dataframes for downstream analysis (the authors' cell 20), per series
site_median = {}
for series in SERIES:
    for site in tw.HEPG2_SITES:
        df = HepG2_Norm_Reduced_Median[series][HepG2_Norm_Reduced_Median[series]["Metadata_Partner"] == site].copy()
        df['Metadata_EOS_mod'] = site + '_' + df['Metadata_EOS'].astype(str)
        site_median[series, site] = df

pairing_before = {}
for series in SERIES:
    print(f"\\n=== {label(series)}")
    for a, b in SITE_PAIRS:
        random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
        pairing_before[series, a, b] = compute_percent_pairing(site_median[series, a], site_median[series, b], a, b)
'''),
        code('''
%%time
spread_before = tw.pairing_spread({(s, a, b): (site_median[s, a], site_median[s, b], a, b, 'Metadata_EOS_mod', "partner_site")
                                   for s in SERIES for a, b in SITE_PAIRS})

def pairing_table(fixed, spread):
    rows = []
    for (s, a, b), df in fixed.items():
        sp = spread[spread.key == (s, a, b)]
        rows.append({"x": f"{a}-{b}", "series": s, "percent": float(df.loc[0, "Percent_Pairing"]),
                     "min": sp.percent.min(), "max": sp.percent.max(), "compounds": len(df.loc[0, "Pairing"])})
    return pd.DataFrame(rows)

tab_before = pairing_table(pairing_before, spread_before)
tw.check_seed0(spread_before, {k: v.loc[0, "Percent_Pairing"] for k, v in pairing_before.items()})
fig = tw.percent_figure(tab_before, "Percent pairing between HepG2 sites, before the filters (seed 0; bars: seeds 0-9)",
                        "Percent pairing")
fig.update_layout(width=ns.mm(180), height=ns.mm(70)); fig.show()
show = tab_before.assign(series=tab_before.series.map(label),
                         value=lambda t: t.percent.round(1).astype(str) + " (" + t["min"].round(1).astype(str) + "–" + t["max"].round(1).astype(str) + "; n=" + t.compounds.astype(str) + ")")
show.pivot(index="x", columns="series", values="value")[[label(s) for s in SERIES]]
'''),
        code('''
first = {s: {"signal": pairing_before[s, "FMP", "IMTM"].loc[0, "Pairing"], "null": pairing_before[s, "FMP", "IMTM"].loc[0, "Null_Pairing"],
             "percent": pairing_before[s, "FMP", "IMTM"].loc[0, "Percent_Pairing"], "value_95": pairing_before[s, "FMP", "IMTM"].loc[0, "Value_95"]}
         for s in SERIES}
fig = tw.distribution_panels(first, "Percent Pairing", "FMP vs IMTM, before the filters (the authors' distribution plot)",
                             "Correlation between compounds")
fig.update_layout(width=ns.mm(180), height=ns.mm(60)); fig.show()
'''),
        note("pairing_before"),
        md('''
## 6. Activity filter and percent replicating per site (the authors' cells 29–43)

`UTIL.remove_low_active` (a compound is active if at least 5 % of its features deviate by 3 or
more), then `UTIL.remove_non_reproducible` (percent replicating: median correlation between the 4
replicate wells vs random groups of 4 different compounds, 10,000 draws; the cut-off is capped
at 0.6). Published percent replicating (authors' output, FMP / IMTM / MEDINA / USC): 89.7 and the
others printed in their notebook.
'''),
        code('''
key_col = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner", 'Metadata_EOS_mod']
active, active_replicating, corr_replicating = {}, {}, {}
for series in SERIES:
    print(f"\\n=== {label(series)}")
    for site in tw.HEPG2_SITES:
        HepG2_active, HepG2_low_active = UTIL.remove_low_active(site_median[series, site],
                                                           key_col,
                                                           3.0,
                                                           5.0)
        active[series, site] = HepG2_active
        print(site, "HepG2 active:", len(HepG2_active["Metadata_EOS"].unique()),
              "| low-active:", len(HepG2_low_active["Metadata_EOS"].unique()))

        HepG2_Norm_Reduced = HepG2_reduced[series][HepG2_reduced[series]["Metadata_Partner"] == site].copy()
        HepG2_Norm_Reduced_active = HepG2_Norm_Reduced[
            (HepG2_Norm_Reduced['Metadata_EOS'].isin(HepG2_active['Metadata_EOS']))]

        random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
        active_replicating[series, site], corr_replicating[series, site] = UTIL.remove_non_reproducible(
            HepG2_Norm_Reduced_active,
            n_samples = 10000,
            n_replicates = 4,
            ID_col = "Metadata_EOS",
            description = "Data_50")
'''),
        code('''
%%time
rep_jobs = {}
for series in SERIES:
    for site in tw.HEPG2_SITES:
        d = HepG2_reduced[series][HepG2_reduced[series]["Metadata_Partner"] == site]
        d = d[d['Metadata_EOS'].isin(active[series, site]['Metadata_EOS'])]
        rep_jobs[series, site] = (d, dict(n_samples=10000, n_replicates=4, ID_col="Metadata_EOS", description="Data_50"))
spread_rep = tw.replicating_spread(rep_jobs)
tw.check_seed0(spread_rep, {k: v.loc[0, "Percent_Replicating"] for k, v in corr_replicating.items()})
rows = []
for (series, site), df in corr_replicating.items():
    sp = spread_rep[spread_rep.key == (series, site)]
    rows.append({"x": site, "series": series, "percent": float(df.loc[0, "Percent_Replicating"]),
                 "min": sp.percent.min(), "max": sp.percent.max(),
                 "active compounds": active[series, site]["Metadata_EOS"].nunique(),
                 "kept (active + replicating)": active_replicating[series, site]["Metadata_EOS"].nunique()})
tab_rep = pd.DataFrame(rows)
fig = tw.percent_figure(tab_rep, "Percent replicating per HepG2 site, active compounds (seed 0; bars: seeds 0-9)",
                        "Percent replicating")
fig.update_layout(width=ns.mm(120), height=ns.mm(70)); fig.show()
tab_rep.assign(series=tab_rep.series.map(label)).set_index(["x", "series"]).round(1)
'''),
        note("replicating"),
        md('''
## 7. Percent pairing across sites after the filters (the authors' cells 44–54; Fig 3D, S8A–F)

Only active, replicating compounds (and the controls) of each site. Published (authors' output):
68.3 / 56.9 / 54.9 / 54.1 / 57.5 / 64.1 (paper text: 54–68 %).
'''),
        code('''
site_median_filtered = {}
for series in SERIES:
    for site in tw.HEPG2_SITES:
        m = site_median[series, site]
        site_median_filtered[series, site] = m[(m['Metadata_EOS'].isin(active_replicating[series, site]['Metadata_EOS']))]
pairing_after = {}
for series in SERIES:
    print(f"\\n=== {label(series)}")
    for a, b in SITE_PAIRS:
        random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
        pairing_after[series, a, b] = compute_percent_pairing(site_median_filtered[series, a], site_median_filtered[series, b], a, b)
'''),
        code('''
%%time
spread_after = tw.pairing_spread({(s, a, b): (site_median_filtered[s, a], site_median_filtered[s, b], a, b, 'Metadata_EOS_mod', "partner_site")
                                  for s in SERIES for a, b in SITE_PAIRS})
tab_after = pairing_table(pairing_after, spread_after)
tw.check_seed0(spread_after, {k: v.loc[0, "Percent_Pairing"] for k, v in pairing_after.items()})
fig = tw.percent_figure(tab_after, "Percent pairing between HepG2 sites, after the filters (Fig 3D; seed 0; bars: seeds 0-9)",
                        "Percent pairing")
fig.update_layout(width=ns.mm(180), height=ns.mm(70)); fig.show()
show = tab_after.assign(series=tab_after.series.map(label),
                        value=lambda t: t.percent.round(1).astype(str) + " (" + t["min"].round(1).astype(str) + "–" + t["max"].round(1).astype(str) + "; n=" + t.compounds.astype(str) + ")")
show.pivot(index="x", columns="series", values="value")[[label(s) for s in SERIES]]
'''),
        code('''
first = {s: {"signal": pairing_after[s, "FMP", "IMTM"].loc[0, "Pairing"], "null": pairing_after[s, "FMP", "IMTM"].loc[0, "Null_Pairing"],
             "percent": pairing_after[s, "FMP", "IMTM"].loc[0, "Percent_Pairing"], "value_95": pairing_after[s, "FMP", "IMTM"].loc[0, "Value_95"]}
         for s in SERIES}
fig = tw.distribution_panels(first, "Percent Pairing", "FMP vs IMTM, after the filters (the authors' distribution plot)",
                             "Correlation between compounds")
fig.update_layout(width=ns.mm(180), height=ns.mm(60)); fig.show()
out = tw.THREE_WAY / "cross_site"; out.mkdir(exist_ok=True)
pd.concat([tab_before.assign(step="before filters"), tab_after.assign(step="after filters")]).to_csv(out / "percent_pairing.csv", index=False)
tab_rep.to_csv(out / "percent_replicating.csv", index=False)
closeness.to_csv(out / "umap_closeness.csv", index=False)
print("tables written to", out)
'''),
        note("pairing_after"),
        md('''
## 8. Percent matching across sites (cells 56+, Fig S8G–L): not run

It needs the MOA annotation `2022-05-13_MOA_Broad.csv`, which is not in either Zenodo record nor
in the repository (its maker, `Annot_file.ipynb`, needs three more undeposited files). With ~40
compounds per site, almost no MOA would have the 3 compounds the authors require anyway.
'''),
    ]


# ====================================================================== per-site feature selection

FS_PAPER = {  # published Table 1 + Suppl_FeatureReduction
    "FMP_U2OS": dict(features=738, toxic=177, low_active=690, non_replicating=261, after=1339, rep=83.7),
    "FMP_HepG2": dict(features=654, toxic=103, low_active=1503, non_replicating=72, after=789, rep=91.6),
    "IMTM_HepG2": dict(features=630, toxic=118, low_active=1673, non_replicating=89, after=587, rep=86.8),
    "MEDINA_HepG2": dict(features=575, toxic=80, low_active=1542, non_replicating=104, after=741, rep=87.7),
    "USC_HepG2": dict(features=627, toxic=92, low_active=1768, non_replicating=34, after=573, rep=94.4),
}


def fs_notebook(datasets, authors_name, tox_key, active_key):
    fmp = len(datasets) == 2
    paper = {d: FS_PAPER[d] for d in datasets}
    cells = [
        md(f'''
# cpg0036 — Feature selection and filters, three-way ({", ".join(datasets)})

The authors' `{authors_name}`, run on the series: `UTIL.feature_reduction` (variance 0.1/0.1,
outliers 100, correlation 0.9), consensus, toxic filter (`UTIL.remove_tox`, key
`{tox_key}`), percent replicating (`UTIL.remove_non_reproducible`), activity filter
(`UTIL.remove_low_active`, key `{active_key}`), percent replicating again, and the filtered
consensus profiles. Paper outputs: Table 1 rows, Suppl_FeatureReduction, Fig S5 (percent
replicating){", Fig 4C/4D (overlap of low-active and non-replicating compounds between the cell lines)" if fmp else ""}.

Category (b) after feature reduction: the toxic cut-off is "median - 2.5 SD of the whole data set"
(with a floor of 50 cells, which matters for the subsets' 4-field wells), and percent replicating
compares each compound's 4 replicates with random groups drawn from ~40 compounds instead of
2,464. The counts below are therefore counts among the subset's ~40 compounds, not comparable
in size to Table 1; Original (full), B1001 wells gives the like-with-like reference.

Outputs (`_low-active`, `_non-replicating`, `_norm_reduced_filtered(_median)`) of the B1001 and
subset series are written to `three_way/<series>/results_3way/` (read by
`Correlation_PosControls_3way` and `4_Comparison_Cell_Lines_3way`); Original (full) uses the
published files there, so its outputs here are not written. The `ProfileViz` files (input of the
Morpheus heat maps, Fig S4) are not made.
'''),
        md(SERIES_MD),
        md(SEED_MD),
        code('''
from datetime import date
import pandas as pd
import os
import glob
import pycytominer
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn2
''' + SETUP_IMPORTS + f'''
DATASETS = {datasets!r}
PAPER = {paper!r}
'''),
        md("## 1. Inputs (the authors' file pick, once per series)"),
        code('''
data_Norm = {}
for series in [FULL, SUBSET, PREDICTED]:
    input_path = tw.INPUT_PATH[series]  # CellPaintMONO: one results/ folder per series
    for dataset in DATASETS:
        file_type = '/*[0-9]_' + dataset + '_norm.csv'
        files = glob.glob(input_path + file_type)

        ### gets latest file
        max_file = max(files, key=os.path.getctime)

        ### load file
        data_Norm[dataset, series] = pd.read_csv(max_file)
        print(f"{label(series):20s} {max_file}  {data_Norm[dataset, series].shape}")
for dataset in DATASETS:
    data_Norm[dataset, FULL_B1001] = tw.restrict_to_subset(data_Norm[dataset, FULL], dataset)
    print(f"{label(FULL_B1001):20s} {dataset}  {data_Norm[dataset, FULL_B1001].shape}")
'''),
        md('''
## 2. Feature reduction (the authors' feature-reduction cell) and feature-selection comparison

Published numbers of kept features: ''' + ", ".join(f"{d} {p['features']}" for d, p in paper.items()) + '''.
Rules: `drop_na_columns` (missing values), `variance_threshold` (almost the same value in every
well), `drop_outliers` (a value beyond +-100 in some well), `correlation_threshold` (a near-copy,
Pearson r > 0.9, of another feature; one of each correlated group is kept, so a small change in the
data can swap which one survives). Each feature is listed under the first step that removed it.
'''),
        code('''
Reduced, kept, rules = {}, {}, {}
for dataset in DATASETS:
    for series in SERIES:
        print(f"\\n========== {dataset}: {label(series)}")
        # feature reduction
        print("Feature reduction with correlation threshold 0.9 and Outlier threshold 100")
        Reduced[dataset, series] = UTIL.feature_reduction(data_Norm[dataset, series],
                                                 variance_freq_cut=0.1,
                                                 variance_unique_cut=0.1,
                                                 outlier_cutoff=100,
                                                 corr_threshold = 0.9,
                                                 print_stats = True)
        kept[dataset, series] = UTIL.get_feature_vector(Reduced[dataset, series])
        rules[dataset, series] = tw.feature_rules(data_Norm[dataset, series], kept[dataset, series])
'''),
        code('''
out = tw.THREE_WAY / "feature_selection"; out.mkdir(exist_ok=True)
fs = {}
for dataset in DATASETS:
    k = {s: kept[dataset, s] for s in SERIES}
    r = {s: rules[dataset, s] for s in SERIES}
    print(f"\\n==================== {dataset} (published: {PAPER[dataset]['features']} features kept)")
    display(tw.rule_counts(r, k, len(UTIL.get_feature_vector(data_Norm[dataset, FULL]))))
    counts_, features_ = tw.selection_comparison(k, r)
    fs[dataset] = features_
    display(counts_)
    features_.to_csv(out / f"{dataset}_features_differing.csv", index=False)
    k_sub, k_pred = f"kept: {label(SUBSET)}", f"kept: {label(PREDICTED)}"
    diff = features_[features_[k_sub] != features_[k_pred]]
    print(f"Features kept by only one of Original (subset) / MicroSplit (subset): {len(diff)}; rule in the other series:")
    display(pd.concat([
        diff[diff[k_sub]][f"removed by: {label(PREDICTED)}"].value_counts().rename("kept only by Original (subset): removed in MicroSplit by"),
        diff[diff[k_pred]][f"removed by: {label(SUBSET)}"].value_counts().rename("kept only by MicroSplit (subset): removed in Original (subset) by"),
    ], axis=1).fillna(0).astype(int))
    print("per-feature table:", out / f"{dataset}_features_differing.csv", "(first 25 rows below)")
    display(features_.head(25))
'''),
        note("fs_" + "_".join(datasets)),
        md("## 3. Consensus with cell number (the authors' consensus cell; their `_norm_reduced_Median_Cell-Number.csv`)"),
        code('''
Norm_Reduced_Median = {}
for (dataset, series), reduced in Reduced.items():
    ## gets feature vector
    Features_Reduced = UTIL.get_feature_vector(reduced)
    Features_Reduced.append("Metadata_Object_Count")

    Norm_Reduced_Median[dataset, series] = pycytominer.consensus(
            profiles = reduced, # A file or pandas DataFrame of profile data
            replicate_columns = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"],
            operation = "median", # (str) – The method used to form consensus profiles, defaults to “median”
            features = Features_Reduced, # (str, list) – The features to collapse, defaults to “infer”
    )
    # Moves position of Metadata_Object_Count column
    column_to_move = Norm_Reduced_Median[dataset, series].pop("Metadata_Object_Count")
    Norm_Reduced_Median[dataset, series].insert(4, "Metadata_Object_Count", column_to_move)
    print(dataset, label(series), Norm_Reduced_Median[dataset, series].shape)
'''),
        md('''
## 4. Remove toxic compounds, raw percent replicating

`UTIL.remove_tox`: conditions whose median cell count is below median - 2.5 SD of the data set
(at least 50) are removed. Its histogram (`plot_distribution=True`) is switched off here
(display only). Then percent replicating on the remaining wells.
'''),
        code(f'''
Reduced_Tox, Reduced_Tox_Cond = {{}}, {{}}
for (dataset, series), reduced in Reduced.items():
    print(f"\\n=== {{dataset}}: {{label(series)}}")
    Reduced_Tox[dataset, series], Reduced_Tox_Cond[dataset, series] = UTIL.remove_tox(
        reduced,
        key_col = {tox_key!r},
        SD_Threshold = 2.5,
        plot_distribution = False)  # CellPaintMONO: was True; display only
    print("compounds left:", len(Reduced_Tox[dataset, series]["Metadata_EOS"].unique()))

replicating_raw = {{}}
for key, tox in Reduced_Tox.items():
    random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
    _, replicating_raw[key] = UTIL.remove_non_reproducible(
        tox,
        n_samples = 10000,
        n_replicates = 4,
        ID_col = "Metadata_EOS",
        description = "Data_50")
'''),
        md('''
## 5. Activity (induction) filter and percent replicating after it

Consensus of the non-toxic wells, `UTIL.remove_low_active` (3.0, 5.0), then
`UTIL.remove_non_reproducible` on the active compounds' wells; the filtered wells and their
consensus are the authors' `_norm_reduced_filtered(_median).csv`.
'''),
        code(f'''
Norm_Reduced_Median_tox, active, low_active, active_replicating, replicating_active = {{}}, {{}}, {{}}, {{}}, {{}}
Norm_Reduced_Filtered_Median, non_replicating = {{}}, {{}}
for (dataset, series), tox in Reduced_Tox.items():
    print(f"\\n=== {{dataset}}: {{label(series)}}")
    ## gets feature vector
    Features_Norm_Reduced = UTIL.get_feature_vector(tox)

    Norm_Reduced_Median_tox[dataset, series] = pycytominer.consensus(
            profiles = tox,
            replicate_columns = ["Metadata_EOS", "Metadata_Plate","Metadata_Concentration", "Metadata_Partner"],
            operation = "median",
            features = Features_Norm_Reduced,
    )

    key_col = {active_key!r}

    HepG2_active, HepG2_low_active = UTIL.remove_low_active(Norm_Reduced_Median_tox[dataset, series],
                                                       key_col,
                                                       3.0,
                                                       5.0)
    active[dataset, series], low_active[dataset, series] = HepG2_active, HepG2_low_active
    print("active:", len(HepG2_active["Metadata_EOS"].unique()), "| low-active:", len(HepG2_low_active["Metadata_EOS"].unique()))

    ## Filter non active compounds from non consensus dataframe
    Reduced_Tox_active = tox[(tox['Metadata_EOS'].isin(HepG2_active['Metadata_EOS']))]

    random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
    active_replicating[dataset, series], replicating_active[dataset, series] = UTIL.remove_non_reproducible(
        Reduced_Tox_active,
        n_samples = 10000,
        n_replicates = 4,
        ID_col = "Metadata_EOS",
        description = "Data_50")

    # save non replicating compounds
    nr = Reduced_Tox_active[(~Reduced_Tox_active['Metadata_EOS'].isin(active_replicating[dataset, series]['Metadata_EOS']))]
    non_replicating[dataset, series] = pd.DataFrame(nr["Metadata_EOS"].unique(), columns = ["Metadata_EOS"])

    ## Consensus Tox, Induction, Replication Filter
    Norm_Reduced_Filtered_Median[dataset, series] = pycytominer.consensus(
            profiles = active_replicating[dataset, series],
            replicate_columns = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"],
            operation = "median",
            features = Features_Norm_Reduced,
    )

    if series != FULL:  # CellPaintMONO: Original (full) keeps the published files; others go to three_way/<series>/results_3way/
        output_path = tw.out_dir(series)
        pd.DataFrame(HepG2_low_active["Metadata_EOS"].unique(), columns = ["Metadata_EOS"]).to_csv(
            output_path + str(date.today()) + f"_{{dataset}}_low-active.csv", index = False)
        active_replicating[dataset, series].to_csv(output_path + str(date.today()) + f"_{{dataset}}_norm_reduced_filtered.csv", index = False)
        non_replicating[dataset, series].to_csv(output_path + str(date.today()) + f"_{{dataset}}_non-replicating.csv", index = False)
        Norm_Reduced_Filtered_Median[dataset, series].to_csv(
            output_path + str(date.today()) + f"_{{dataset}}_norm_reduced_filtered_median.csv", index = False)
'''),
        md('''
## 6. Percent replicating and the seed (Fig S5 / Fig 3C replicating values)

Seed 0 as above, and the range over seeds 0–9. Published percent replicating after the
filters: ''' + ", ".join(f"{d} {p['rep']}" for d, p in paper.items()) + '''.
'''),
        code('''
%%time
jobs = {}
for (dataset, series), tox in Reduced_Tox.items():
    kw = dict(n_samples=10000, n_replicates=4, ID_col="Metadata_EOS", description="Data_50")
    jobs[dataset, series, "raw (after toxic filter)"] = (tox, kw)
    jobs[dataset, series, "after activity filter"] = (tox[tox['Metadata_EOS'].isin(active[dataset, series]['Metadata_EOS'])], kw)
spread = tw.replicating_spread(jobs)
tw.check_seed0(spread, {**{(d, s_, "raw (after toxic filter)"): v.loc[0, "Percent_Replicating"] for (d, s_), v in replicating_raw.items()},
                        **{(d, s_, "after activity filter"): v.loc[0, "Percent_Replicating"] for (d, s_), v in replicating_active.items()}})
rows = []
for (dataset, series, step) in jobs:
    fixed = (replicating_raw if step.startswith("raw") else replicating_active)[dataset, series]
    sp = spread[spread.key == (dataset, series, step)]
    rows.append({"dataset": dataset, "step": step, "x": f"{dataset}<br>{step}", "series": series,
                 "percent": float(fixed.loc[0, "Percent_Replicating"]), "threshold": float(fixed.loc[0, "Value_95"]),
                 "min": sp.percent.min(), "max": sp.percent.max()})
tab_rep = pd.DataFrame(rows)
fig = tw.percent_figure(tab_rep, "Percent replicating (seed 0; bars: seeds 0-9)", "Percent replicating")
fig.update_layout(width=ns.mm(120 if len(DATASETS) == 1 else 180), height=ns.mm(70)); fig.show()
tab_rep.assign(series=tab_rep.series.map(label)).drop(columns="x").set_index(["dataset", "step", "series"]).round(2)
'''),
        code('''
for dataset in DATASETS:
    res = {s: {"signal": replicating_active[dataset, s].loc[0, "Replicating"], "null": replicating_active[dataset, s].loc[0, "Null_Replicating"],
               "percent": replicating_active[dataset, s].loc[0, "Percent_Replicating"], "value_95": replicating_active[dataset, s].loc[0, "Value_95"]}
           for s in SERIES}
    fig = tw.distribution_panels(res, "Percent Replicating", f"{dataset}: replicate correlation after the activity filter (Fig S5)",
                                 "Replicate correlation")
    fig.update_layout(width=ns.mm(180), height=ns.mm(60)); fig.show()
'''),
        note("rep_" + "_".join(datasets)),
        md('''
## 7. Table 1, three-way

Toxic: two numbers. (i) The paper's Table 1 rule (`5_Missing_Toxicity` / `Missing_Toxicity_<SITE>`
notebooks): compounds whose consensus cell count (the `2_Normalization` consensus,
`_norm_median_full`) is below median - 2.5 SD, **plus** library compounds with no profile at all
(no cells left: the authors count them as toxic). Column "toxic (Table 1 rule)" = both together;
"of which missing" = the second part. For the subsets "missing" counts the subset design's compounds
with no profile. (Before 2026-12-16 the column left the missing compounds out, so Original (full)
showed e.g. 159 at FMP U2OS next to the paper's 177; deviation note D-36-3.)
(ii) What `remove_tox` removed in this notebook. Low active, non-replicating and "after filtering"
are the authors' counts of compounds (unique `Metadata_EOS`, controls included). Seed 0.
'''),
        code('''
rows = []
for dataset in DATASETS:
    for series in SERIES:
        # the 2_Normalization consensus (norm_median_full) and the Missing_Toxicity rule
        nm = data_Norm[dataset, series]
        feats = UTIL.get_feature_vector(nm) + ["Metadata_Object_Count"]
        median_full = pycytominer.consensus(profiles=nm, replicate_columns=["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"],
                                            operation="median", features=feats)
        SD_Threshold = 2.5
        tox_threshold_1 = median_full["Metadata_Object_Count"].median() - (SD_Threshold * median_full["Metadata_Object_Count"].std())
        Toxic_conditions_1 = median_full.loc[median_full["Metadata_Object_Count"] < tox_threshold_1]
        # CellPaintMONO: the paper's Table 1 toxic count also includes compounds with no profile (5_Missing_Toxicity)
        missing = tw.library_compounds(series, dataset) - set(median_full["Metadata_EOS"])
        toxic_all = set(Toxic_conditions_1["Metadata_EOS"]) | missing
        rows.append({
            "dataset": dataset, "series": label(series),
            "compounds (incl. controls)": nm["Metadata_EOS"].nunique(),
            "features kept": len(kept[dataset, series]),
            "toxic (Table 1 rule)": len(toxic_all),
            "of which missing": len(missing),
            "toxic cut-off (cells)": round(tox_threshold_1, 1),
            "removed by remove_tox": Reduced_Tox_Cond[dataset, series]["Metadata_EOS"].nunique(),
            "low active": low_active[dataset, series]["Metadata_EOS"].nunique(),
            "non-replicating": non_replicating[dataset, series]["Metadata_EOS"].nunique(),
            "after filtering": Norm_Reduced_Filtered_Median[dataset, series]["Metadata_EOS"].nunique(),
            "% replicating (after activity filter)": float(replicating_active[dataset, series].loc[0, "Percent_Replicating"]),
        })
    p = PAPER[dataset]
    rows.append({"dataset": dataset, "series": "paper (Table 1)", "features kept": p["features"], "toxic (Table 1 rule)": p["toxic"],
                 "low active": p["low_active"], "non-replicating": p["non_replicating"], "after filtering": p["after"],
                 "% replicating (after activity filter)": p["rep"]})
table1 = pd.DataFrame(rows).set_index(["dataset", "series"])
table1.to_csv(tw.THREE_WAY / "feature_selection" / f"table1_{'_'.join(DATASETS)}.csv")
table1
'''),
        note("t1_" + "_".join(datasets)),
    ]
    if fmp:
        cells += [
            md('''
## 8. Fig 4C / 4D, three-way: low-active and non-replicating compounds shared by U2OS and HepG2

The authors' Venn diagrams (merge of the two lists, `indicator=True`), as counts per series.
'''),
            code('''
rows = []
for series in SERIES:
    for what, lists in [("low active (Fig 4C)", low_active), ("non-replicating (Fig 4D)", non_replicating)]:
        u = set(lists["FMP_U2OS", series]["Metadata_EOS"])
        h = set(lists["FMP_HepG2", series]["Metadata_EOS"])
        rows.append({"series": label(series), "list": what, "U2OS only": len(u - h), "HepG2 only": len(h - u), "both": len(u & h)})
pd.DataFrame(rows).set_index(["list", "series"])
'''),
            note("venn_fmp"),
        ]
    return cells


# ====================================================================== positive controls


def poscontrols_notebook():
    return [
        md('''
# cpg0036 — Correlation of the positive controls, three-way (`QC_Correlation_Controls.pdf`, plate B1001)

The authors' `Revision/Correlation_PosControls/Correlation_PosControls.ipynb`, run on the series
for plate B1001 (the only plate of the subsets). Per plate and replicate: correlation between the
two wells of each positive control (nocodazole, tetrandrine), between the two controls' medians,
and between each control and DMSO (the authors' helper functions, unchanged); and the authors'
heat map of the controls' replicate medians on plate B1001 (`correlation_ctrl_plate`; its seaborn
heat map is redrawn in plotly).

Each series uses its own reduced features: the published `_norm_reduced_filtered.csv` for
Original (full), the `_norm_reduced_filtered.csv` written by the three-way feature-selection
notebooks (`three_way/<series>/results_3way/`) for the others; the authors' code takes those columns
from the unfiltered `_norm.csv`. Run the feature-selection notebooks first. FMP U2OS R1 has no
positive-control wells in the subsets.
'''),
        md(SERIES_MD),
        code('''
from datetime import date
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
''' + SETUP_IMPORTS),
        md("## 1. Load and process (the authors' cells 4–16, per data set and series)"),
        code('''
reduced_path = {FULL: tw.INPUT_PATH[FULL], FULL_B1001: tw.out_dir(FULL_B1001),
                SUBSET: tw.out_dir(SUBSET), PREDICTED: tw.out_dir(PREDICTED)}
reduced_unfiltered = {}
for series in SERIES:
    for dataset in tw.DATASETS:
        if series == FULL_B1001:
            data = tw.restrict_to_subset(pd.read_csv(tw.latest(tw.INPUT_PATH[FULL], dataset + '_norm.csv')), dataset)
        else:
            data = pd.read_csv(tw.latest(tw.INPUT_PATH[series], dataset + '_norm.csv'))
        reduced_file = tw.latest(reduced_path[series], dataset + '_norm_reduced_filtered.csv')
        data_reduced = pd.read_csv(reduced_file)
        columns_after_reduction = data_reduced.columns.intersection(data.columns)
        reduced_unfiltered[dataset, series] = data[columns_after_reduction].copy()
        print(f"{dataset:13s} {label(series):30s} {os.path.basename(reduced_file)}  {reduced_unfiltered[dataset, series].shape}")
'''),
        md("## 2. The authors' helper functions (cells 18–20), unchanged"),
        code('''
def get_pos_control_correlation(input_dataframe, pos_ctrl_string, input_features):

    pos_ctrl_dataframe = input_dataframe.loc[input_dataframe['Metadata_EOS'] == pos_ctrl_string]

    corr_pos_ctrl = None

    if (len(pos_ctrl_dataframe) == 2 ):

        well_1_features = pos_ctrl_dataframe.iloc[0][input_features].values
        well_2_features = pos_ctrl_dataframe.iloc[1][input_features].values

        corr = np.corrcoef(well_1_features.astype(float), well_2_features.astype(float))
        np.fill_diagonal(corr, np.nan)

        corr_pos_ctrl = np.nanmedian(corr)

    return corr_pos_ctrl

def get_median_pos_ctrl_correlation(input_dataframe, input_features):

    tetrandrine_dataframe = input_dataframe.loc[input_dataframe['Metadata_EOS'] == 'Tetrandrine']
    tetrandrine_median_features = tetrandrine_dataframe[input_features].median(axis=0)

    nocodazole_dataframe = input_dataframe.loc[input_dataframe['Metadata_EOS'] == 'Nocodazole']
    nocodazole_median_features = nocodazole_dataframe[input_features].median(axis=0)

    corr = np.corrcoef(tetrandrine_median_features.astype(float), nocodazole_median_features.astype(float))
    np.fill_diagonal(corr, np.nan)

    return np.nanmedian(corr)

def get_median_pos_dmso_correlation(input_dataframe, pos_ctrl_string, input_features):

    pos_ctrl_dataframe = input_dataframe.loc[input_dataframe['Metadata_EOS'] == pos_ctrl_string]
    pos_ctrl_median_features = pos_ctrl_dataframe[input_features].median(axis=0)

    dmso_dataframe = input_dataframe.loc[input_dataframe['Metadata_EOS'] == 'DMSO']
    dmso_median_features = dmso_dataframe[input_features].median(axis=0)

    corr = np.corrcoef(dmso_median_features.astype(float), pos_ctrl_median_features.astype(float))
    np.fill_diagonal(corr, np.nan)

    return np.nanmedian(corr)
'''),
        md('''
## 3. Correlation within each plate (the authors' cells 22–24), plate B1001 x R1–R4

The authors' loop over plates, run on plate B1001 for every data set and series.
'''),
        code('''
rows = []
for (dataset, series), df in reduced_unfiltered.items():
    df = df.copy()
    df["Metadata_Plate_name"] = df["Metadata_Plate"] + "_" + df["Metadata_Batch"]
    for plate_name in sorted(n for n in df["Metadata_Plate_name"].unique() if n.startswith(tw.PLATE + "_")):
        plate_df = df[df["Metadata_Plate_name"] == plate_name]
        features = UTIL.get_feature_vector(plate_df)
        rows.append({"dataset": dataset, "series": series, "plate": plate_name,
                     'Nocodazole': get_pos_control_correlation(plate_df, 'Nocodazole', features),
                     'Tetrandrine': get_pos_control_correlation(plate_df, 'Tetrandrine', features),
                     'Noco_vs_Tet': get_median_pos_ctrl_correlation(plate_df, features),
                     'Noco_vs_DMSO': get_median_pos_dmso_correlation(plate_df, 'Nocodazole', features),
                     'Tet_vs_DMSO': get_median_pos_dmso_correlation(plate_df, 'Tetrandrine', features)})
plate_qc = pd.DataFrame(rows)
summary = plate_qc.groupby(["dataset", "series"])[['Nocodazole', 'Tetrandrine', 'Noco_vs_Tet', 'Noco_vs_DMSO', 'Tet_vs_DMSO']].median()
summary = summary.reset_index().assign(series=lambda t: t.series.map(label)).set_index(["dataset", "series"]).round(2)
print("Median over the 4 replicate plates of B1001 (correlations; Nocodazole / Tetrandrine = the two wells of that control)")
summary
'''),
        code('''
import plotly.graph_objects as go
from plotly.subplots import make_subplots
cols = ['Nocodazole', 'Tetrandrine', 'Noco_vs_Tet', 'Noco_vs_DMSO', 'Tet_vs_DMSO']
fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols, shared_yaxes=True, horizontal_spacing=0.02)
for c, col in enumerate(cols, start=1):
    for s in SERIES:
        d = plate_qc[plate_qc.series == s]
        fig.add_trace(go.Box(x=d["dataset"], y=d[col].astype(float), name=label(s), legendgroup=s, showlegend=c == 1,
                             marker=dict(color=tw.color(s), size=2), line=dict(color=tw.color(s), width=ns.LINE_PT),
                             fillcolor=tw.color(s, 0.3), boxpoints="all", jitter=0.4, pointpos=0,
                             offsetgroup=s, alignmentgroup=f"c{c}"), row=1, col=c)
    fig.update_xaxes(tickangle=90, categoryorder="array", categoryarray=tw.DATASETS, row=1, col=c)
fig.update_yaxes(title="Correlation (per replicate plate)", range=[-1.05, 1.05], row=1, col=1)
fig.update_layout(boxmode="group", title="Control correlations on plate B1001 (each point: one replicate plate)",
                  margin=dict(l=ns.mm(12), r=ns.mm(2), t=ns.mm(10), b=ns.mm(34)))
ns.legend_below(fig, below_mm=27, height_mm=80)
fig = ns.apply(fig); fig.update_layout(width=ns.mm(180), height=ns.mm(80)); fig.show()
'''),
        note("pc_table"),
        md('''
## 4. Heat maps of the controls' replicate medians on plate B1001 (the authors' `correlation_ctrl_plate`, cells 26–31)

The authors' code computes the matrix; only its seaborn heat map is replaced (plotly, three
series side by side; Original (full) = all wells of plate B1001).
'''),
        code('''
def correlation_ctrl_matrix(input_dataframe, plate):
    # the authors' correlation_ctrl_plate, up to the correlation matrix (CellPaintMONO: plotting replaced, one plate)
    reduced_unfiltered_plate = input_dataframe[input_dataframe["Metadata_Plate"] == plate]
    features = UTIL.get_feature_vector(reduced_unfiltered_plate)
    reduced_unfiltered_plate_ctrls = reduced_unfiltered_plate[reduced_unfiltered_plate['Metadata_EOS'].isin(['Nocodazole', 'Tetrandrine', 'DMSO'])]
    grouped = reduced_unfiltered_plate_ctrls.groupby(['Metadata_EOS', 'Metadata_Batch'])[features].median().reset_index()
    grouped["Metadata_EOS_Replicate"] = grouped["Metadata_EOS"] + "_" + grouped["Metadata_Batch"]
    custom_order = ['Nocodazole', 'Tetrandrine', 'DMSO']
    df_ordered = grouped[grouped['Metadata_EOS'].isin(custom_order)].sort_values('Metadata_EOS', key=lambda x: x.map({name: idx for idx, name in enumerate(custom_order)}))
    df_ordered = df_ordered.set_index("Metadata_EOS_Replicate")
    corr_matrix_all = df_ordered[features].T.corr()
    return corr_matrix_all

for dataset in tw.DATASETS:
    mats = {s: correlation_ctrl_matrix(reduced_unfiltered[dataset, s], tw.PLATE) for s in [FULL, SUBSET, PREDICTED]}
    fig = tw.control_heatmaps(mats, f"{tw.TITLES[dataset]}, plate B1001: correlation of the controls' replicate medians")
    fig.update_layout(width=ns.mm(180), height=ns.mm(72)); fig.show()
'''),
        note("pc_heat"),
    ]


# ====================================================================== cell-line comparison


def comparison_notebook():
    return [
        md('''
# cpg0036 — U2OS vs HepG2 at FMP, three-way (Fig 4A, compound overlap, Fig 4E percent pairing)

The authors' `Analysis_FMP/4_Comparison_Cell_Lines.ipynb`, run on the series. Category (b): in the
subsets only the ~40 compounds of plate B1001 can pair. Inputs: the filtered consensus profiles
`_norm_reduced_filtered_median.csv` of both cell lines (published for Original (full); written by
`Analysis_FMP/3_Feature-Selection_Filters_3way.ipynb` for the other series: run it first).
One version fix as in the A3 working copy: `utility_functions` at 3e2c351 takes an `option`
argument; the notebook was written for the older version, whose behaviour equals `"cell_line"`.
'''),
        md(SERIES_MD),
        md(SEED_MD),
        code('''
from datetime import date
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn2
import numpy as np
''' + SETUP_IMPORTS),
        md("## 1. Inputs (the authors' cells 4–5, per series)"),
        code('''
input_path = {FULL: tw.INPUT_PATH[FULL], FULL_B1001: tw.out_dir(FULL_B1001), SUBSET: tw.out_dir(SUBSET), PREDICTED: tw.out_dir(PREDICTED)}
data_U2OS_Median, data_HepG2_Median = {}, {}
for series in SERIES:
    max_file_U2OS_Median = tw.latest(input_path[series], 'FMP_U2OS_norm_reduced_filtered_median.csv')
    data_U2OS_Median[series] = pd.read_csv(max_file_U2OS_Median)
    max_file_HepG2_Median = tw.latest(input_path[series], 'FMP_HepG2_norm_reduced_filtered_median.csv')
    data_HepG2_Median[series] = pd.read_csv(max_file_HepG2_Median)
    print(f"{label(series):30s} {max_file_U2OS_Median} {data_U2OS_Median[series].shape} | {os.path.basename(max_file_HepG2_Median)} {data_HepG2_Median[series].shape}")
'''),
        md('''
## 2. Fig 4A (features) and the compound overlap after the filters (the authors' cells 6–14)

Published: U2OS 738 and HepG2 654 features; the counts below are the Venn numbers.
'''),
        code('''
rows = []
for series in SERIES:
    key_col = ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"]
    U2OS_feature_df = data_U2OS_Median[series].drop(columns=key_col)
    HepG2_feature_df = data_HepG2_Median[series].drop(columns=key_col)
    venn_1 = U2OS_feature_df.columns
    venn_2 = HepG2_feature_df.columns
    venn_3 = list(set(venn_1) & set(venn_2))
    venn_1_cpd = data_U2OS_Median[series]["Metadata_EOS"].unique()
    venn_2_cpd = data_HepG2_Median[series]["Metadata_EOS"].unique()
    venn_3_cpd = list(set(venn_1_cpd) & set(venn_2_cpd ))
    rows.append({"series": label(series),
                 "features U2OS only": len(venn_1) - len(venn_3), "features HepG2 only": len(venn_2) - len(venn_3), "features both": len(venn_3),
                 "compounds U2OS only": len(venn_1_cpd) - len(venn_3_cpd), "compounds HepG2 only": len(venn_2_cpd) - len(venn_3_cpd),
                 "compounds both": len(venn_3_cpd)})
pd.DataFrame(rows).set_index("series")
'''),
        note("cmp_venn"),
        md('''
## 3. Fig 4E: percent pairing U2OS vs HepG2 (the authors' cells 16–24)

Published: 25.9 % (threshold 0.425); A3 rerun 23.9 %, 5 seeded repeats 23.4–26.4 %.
'''),
        code('''
n_samples = 10000
pairing = {}
for series in SERIES:
    data_U2OS_Median[series]['Metadata_Cell_type'] = 'U2OS'
    data_HepG2_Median[series]['Metadata_Cell_type'] = 'HepG2'
    data_U2OS_Median[series]['Metadata_EOS_mod'] = 'U2OS_' + data_U2OS_Median[series]['Metadata_EOS'].astype(str)
    data_HepG2_Median[series]['Metadata_EOS_mod'] = 'HepG2_' + data_HepG2_Median[series]['Metadata_EOS'].astype(str)

    modality_1_df = data_U2OS_Median[series]
    modality_2_df = data_HepG2_Median[series]
    modality_1_perturbation = "U2OS"
    modality_2_perturbation = "HepG2"

    signal = UTIL.correlation_between_modalities(modality_1_df,
                                            modality_2_df,
                                            modality_1_perturbation,
                                            modality_2_perturbation,
                                            'Metadata_EOS',
                                            # CellPaintMONO: version fix (as in the A3 working copy): 'option' argument of utility_functions at 3e2c351
                                            'Metadata_EOS_mod', "cell_line")
    random.seed(tw.SEED)  # CellPaintMONO: fixed seed (same for every series)
    null = UTIL.null_correlation_between_modalities(modality_1_df,
                                               modality_2_df,
                                               modality_1_perturbation,
                                               modality_2_perturbation,
                                               'Metadata_EOS',
                                               'Metadata_EOS_mod',
                                               n_samples, "cell_line")

    prop_5_95, value_95 = UTIL.percent_score(null, signal, how='right')
    pairing[series] = {"signal": signal, "null": null, "percent": '%.1f' % prop_5_95, "value_95": value_95}
    print(f"{label(series):30s} U2OS vs. HepG2: Percent_Matching {prop_5_95:.1f} (threshold {value_95:.3f}; {len(signal)} compounds)")
'''),
        code('''
%%time
spread = tw.pairing_spread({s: (data_U2OS_Median[s], data_HepG2_Median[s], "U2OS", "HepG2", 'Metadata_EOS_mod', "cell_line") for s in SERIES})
tw.check_seed0(spread, {s: pairing[s]["percent"] for s in SERIES})
tab = pd.DataFrame([{"x": "U2OS vs HepG2", "series": s, "percent": float(pairing[s]["percent"]),
                     "min": spread[spread.key == s].percent.min(), "max": spread[spread.key == s].percent.max(),
                     "compounds": len(pairing[s]["signal"])} for s in SERIES])
fig = tw.distribution_panels(pairing, "Percent Pairing", "U2OS vs HepG2 at FMP (Fig 4E; seed 0)", "Correlation between compounds")
fig.update_layout(width=ns.mm(180), height=ns.mm(60)); fig.show()
tab.assign(series=tab.series.map(label)).set_index("series").round(1)
'''),
        note("cmp_pairing"),
    ]


# written from the executed run (seed 0)
NOTES = {
    "missing": """
**What this shows.** Which subset wells are missing and why. Of the 224 planned wells per data set,
both subsets have all 224 at MEDINA and USC, 222 at FMP HepG2, 220 at IMTM and 213 (Original) /
212 (MicroSplit) at FMP U2OS. Nearly all gaps are wells that were never in the subset images
(e.g. FMP U2OS R1 has no positive-control wells at all; I19 and J07 are empty in the published
files too). Two wells were imaged but lost every cell in our cell filter: IMTM R4 I19 (12 / 18
cells in the 4 fields, all removed; the published well has 1,134 cells) and FMP U2OS R4 J07 in
MicroSplit only (166 cells imaged, 1 left in Original (subset), 0 in MicroSplit; the published
well also has just 1 cell, so this is a very toxic compound).
""",
    "table1": """
**What this shows.** The typical number of cells per well (Table 1). Published: 691 (U2OS), 863,
1,293, 1,659, 1,455 (HepG2 sites); we get exactly these. On the same B1001 wells the published
medians are a little lower (636, 816, 1,205, 1,602, 1,341; IMTM with the R4 plate swap undone,
D-36-1). The subsets, with 4 of 9 fields, have about 4/9 of that: 298, 359, 517, 628, 603 (Original)
and 293, 369, 537, 618, 603 (MicroSplit). Scaled x 9/4 they come to 671, 808, 1,163, 1,413, 1,357
(Original) and 659, 829, 1,207, 1,389, 1,356 (MicroSplit), within 6 % of the published B1001 wells
except MEDINA (12–13 % below). MicroSplit and Original (subset) differ by at most 4 %.
""",
    "fig3a": """
**What this shows.** The spread of cells per well at each site. As measured, the two subsets sit
at less than half the published counts (4 of 9 fields). Scaled x 9/4 they lie on top of the
published B1001 wells. The orange and blue outlines are nearly the same everywhere: MicroSplit
segments about as many cells per field as the raw images. The full data have a long tail at
MEDINA (107 wells above 3,500 cells), which plate B1001 hardly has.
""",
    "fig3b": """
**What this shows.** Cells per well in the control wells (Fig 3B): DMSO highest, tetrandrine lower,
nocodazole lowest at every site, in all four series. Scaled x 9/4, median DMSO counts are
920 / 920 / 936 (published / Original / MicroSplit) at FMP HepG2, 1,393 / 1,322 / 1,366 at IMTM,
1,756 / 1,473 / 1,468 at MEDINA, 1,240 / 1,439 / 1,374 at USC, 653 / 691 / 690 in U2OS. The
nocodazole drop (U2OS: 84 published, 109 / 105 subsets) is reproduced by both subsets.
Original (subset) and MicroSplit (subset) differ by less than 10 % in every control; the
differences to the published values come mainly from having only plate B1001 and 4 fields.
""",
    "perwell": """
**What this shows.** Every subset well against the published count of the same well. The points
lie on the diagonal: Pearson r 0.96 / 0.95 (FMP HepG2, Original / MicroSplit), 0.96 / 0.96
(U2OS), 0.98 / 0.98 (IMTM), 0.97 / 0.94 (MEDINA), 0.98 / 0.97 (USC). IMTM was 0.87 / 0.87 before the
R4 plate swap in the published rows was undone (D-36-1, 2026-12-16): our R4 images are the plate the
published files call B1007 R4. The median ratio subset / published is 0.44–0.46 (expected 4/9 =
0.44), except MEDINA 0.38: our CellProfiler finds about 15 % fewer cells than the published one
there, in both subsets alike.
""",
    "figs1": """
**What this shows.** Do wells with many cells at one site also have many at another (Fig S1)?
Published (all plates, 2,594 wells): r 0.48–0.78. On the ~48 wells of B1001 shared by all five
data sets the values are similar for the published B1001 wells (0.48–0.82), Original (subset)
(0.50–0.85) and MicroSplit (subset) (0.44–0.83). MicroSplit is 0.02–0.06 below Original (subset)
for most pairs. With only 48 wells this is category (b): indicative only.
""",
    "cs_fs": """
**What this shows.** Which features the authors' feature reduction keeps on the four HepG2 sites
combined. Published: 492 (we get 492 exactly, every step identical). With only plate B1001 the same
published wells keep 644, Original (subset) 959 and MicroSplit (subset) 1,033. Fewer wells means
fewer extreme values and weaker correlations, so fewer features are dropped. Original (subset) and
MicroSplit (subset) share 710 features; 249 are kept only by Original (subset), 323 only by
MicroSplit. Almost all of these differences come from the correlation step, which keeps one feature
of each correlated group and easily swaps which one; a few from the outlier and variance steps. Of
the 492 published features, Original (subset) keeps 400 and MicroSplit 395.
""",
    "fig3e": """
**What this shows.** Fig 3E: in the published map the four sites form separate clouds (the site
effect the paper describes). 10 of the 492 features are left out here because they blow up (values
beyond ±100, up to 1e18) in one of the subsets (D-36-2, table above). Placed into this map, Original
(subset) lands in the right cloud for each site, close to the same compounds of the published B1001
wells: median distance 0.17–0.31 map units (the placement itself is accurate to 0.08–0.26; IMTM 0.26
because the map's IMTM B1001 points still carry the published plate swap, while the placed B1001
wells have it undone, D-36-1), and the profiles correlate with the published ones at median r
0.86–0.89. MicroSplit (subset) is placed less well: median distance 1.5–2.2 units and profile r
0.48–0.63. Before the two fixes IMTM read r 0.81 (Original) and 0.32 (MicroSplit). So on these
features MicroSplit profiles differ more from the published ones than the raw-image profiles do,
although the site structure is still mostly kept.
""",
    "pairing_before": """
**What this shows.** Percent pairing between sites before the filters (the same compound measured
at two sites looks more alike than two different compounds). Published (authors' run): 34.9 /
31.0 / 30.5 / 31.2 / 28.2 / 29.1; ours with seed 0: 34.7 / 29.9 / 29.0 / 30.8 / 28.6 / 29.3
(seeds 0–9 move them by up to 2 points). On B1001 (43 compounds) the published wells give 35–47 %,
Original (subset) 35–42 %, MicroSplit (subset) 19–35 %: MicroSplit is lower than Original (subset)
for 5 of the 6 site pairs (e.g. IMTM-USC 18.6 vs 37.2 %). With 43 compounds one compound is 2.3
points.
""",
    "replicating": """
**What this shows.** How many active compounds give similar profiles in their 4 replicate wells.
Published (all plates): 84–93 %; FMP 89.7 % equals the authors' printed 89.7. On B1001 (16–29
active compounds per site): published wells 87–91 %, Original (subset) 84–94 %, MicroSplit (subset)
48–73 %. (IMTM published wells were 46 % before the R4 plate swap was undone, D-36-1; now 91 %.)
MicroSplit is lower at every site (FMP 65 vs 90, IMTM 63 vs 91, MEDINA 73 vs 94, USC 48 vs 84 %),
well beyond the seed range (0–10 points). The MicroSplit replicate wells agree less with each other
on these features.
""",
    "pairing_after": """
**What this shows.** Percent pairing between sites after the filters (Fig 3D, S8A–F). Published
(authors' run): 68.3 / 56.9 / 54.9 / 54.1 / 57.5 / 64.1; ours with seed 0: 68.3 / 55.7 / 56.3 /
55.2 / 54.6 / 64.5 (seed range 1–4 points). On B1001 only 8–18 compounds per site pair are left, so
each compound is 6–13 points: published wells 33–64 %, Original (subset) 27–57 %, MicroSplit
(subset) 13–50 %. MicroSplit is again lowest for 5 of 6 pairs, but with so few compounds this is
category (b): indicative only.
""",
    "fs_FMP_U2OS_FMP_HepG2": """
**What this shows.** Features kept per data set. Published: U2OS 738, HepG2 654 (we get exactly
these). On B1001 only: published wells 698 / 635, Original (subset) 980 / 854, MicroSplit (subset)
911 / 870 (U2OS / HepG2). The subsets keep more features mainly because the outlier step removes
far fewer of them on one plate. Original (subset) and MicroSplit share most of their features
(U2OS 728 of 980 / 911; HepG2 569 of 854 / 870); the rest differ almost only through the
correlation step (one feature of a correlated group is kept, which one easily swaps).
""",
    "rep_FMP_U2OS_FMP_HepG2": """
**What this shows.** Percent replicating (Fig S5A/B). Published after the activity filter: U2OS
83.7, HepG2 91.6; ours 83.7 and 91.8 (seed range 91.3–91.8). On B1001: U2OS 79 (published wells) /
52 (Original) / 56 (MicroSplit) %, HepG2 94 / 82 / 67 %. With 25–30 active compounds, one compound is
3–4 points; seeds move the subset values by up to 9 points (U2OS B1001 wells 79–90 %).
""",
    "t1_FMP_U2OS_FMP_HepG2": """
**What this shows.** Table 1 counts. Original (full) reproduces the paper (features 738 / 654, low
active 690 / 1,503, non-replicating 261 / 71, after filtering 1,339 / 790; the paper's 72 / 789
differ by one compound through the random null). Toxic: 177 / 103, equal to the paper: the 2.5 SD
rule gives 159 / 98 and, as in the authors' `5_Missing_Toxicity`, the 18 / 5 library compounds with no
profile count as toxic too (column "of which missing"; before 2026-12-16 this column left them out,
D-36-3). On B1001 (41–43 compounds), every series finds 1–2 toxic compounds; low active: 10–13 (U2OS) and 23–26 (HepG2); compounds left after
filtering: 23 / 15 / 14 (U2OS: published wells / Original / MicroSplit) and 17 / 14 / 10 (HepG2).
""",
    "venn_fmp": """
**What this shows.** Fig 4C/4D: compounds that are low-active or non-replicating in both cell lines.
Published: 602 low-active in both, 4 non-replicating in both. On B1001: 10 (published wells),
10 (Original), 12 (MicroSplit) low-active in both; non-replicating in both 0 / 0 / 2.
""",
}
for site, feats, full, b, o, m, share, rep_full, rep_b, rep_o, rep_m, tox, low, nonrep, after in [
    ("IMTM", "630", "630", "638", "791", "728", "496", "87.0 (paper 86.8)", "95", "100", "67",
     "118, equal to the paper (110 by the rule + 8 library compounds with no profile)", "21–24", "0–5",
     "18 / 18 / 10"),
    ("MEDINA", "575", "575", "540", "743", "797", "530", "87.7 (paper 87.7)", "89", "93", "75",
     "79 (paper 80; the published file has 81)", "23–26", "1–4", "17 / 14 / 12"),
    ("USC", "627", "627", "544", "698", "751", "487", "94.4 (paper 94.4)", "86", "88", "68",
     "91 (paper 92; the published file has 91)", "18–28", "2–8", "12 / 15 / 17"),
]:
    NOTES[f"fs_{site}_HepG2"] = f"""
**What this shows.** Features kept at {site}. Published {feats} (we get {full} exactly). On B1001:
published wells {b}, Original (subset) {o}, MicroSplit (subset) {m}; the two subsets share {share}.
Nearly all differences between the subsets come from the correlation step (one feature of a
correlated group is kept, which one easily swaps); a handful from the outlier and variance steps.
"""
    NOTES[f"rep_{site}_HepG2"] = f"""
**What this shows.** Percent replicating after the activity filter (Fig S5). All plates: {rep_full}.
On B1001 (about 20 active compounds): published wells {rep_b} %, Original (subset) {rep_o} %,
MicroSplit (subset) {rep_m} %. MicroSplit replicates agree less than Original (subset), as at the
other sites; with ~20 compounds one compound is ~5 points (seed ranges in the table).
"""
    NOTES[f"t1_{site}_HepG2"] = f"""
**What this shows.** Table 1 counts. Original (full) reproduces the paper (toxic, by the 2.5 SD rule
plus library compounds with no profile as in the authors' `Missing_Toxicity` notebooks, D-36-3: {tox}; low active, non-replicating and after filtering equal the paper or differ by 1–3 compounds
through the random null). On B1001 (43 compounds): toxic 0–4, low active {low}, non-replicating
{nonrep}, left after filtering {after} (published wells / Original / MicroSplit). Category (b):
counts among ~40 compounds, not comparable in size to Table 1.
"""
NOTES.update({
    "pc_table": """
**What this shows.** On plate B1001 the two wells of each positive control look alike in every
series: nocodazole r 0.92–0.95 (published), 0.90–0.93 (Original subset), 0.90–0.92 (MicroSplit) at
the HepG2 sites; tetrandrine 0.89–0.96 / 0.87–0.94 / 0.88–0.91. In U2OS nocodazole is lower in both
subsets (0.71 / 0.75 vs 0.85; only ~25 cells per nocodazole well in 4 fields). The two controls
differ from each other (r 0.0–0.4) and from DMSO (r about 0) in all series, as in the paper's QC.
""",
    "pc_heat": """
**What this shows.** The replicate medians of each control correlate with each other (red blocks
on the diagonal) and not with the other controls, in all three series. Note: the DMSO-vs-DMSO cells
carry no information in any series: the profiles are normalised to the DMSO wells of each plate,
so a DMSO median is almost exactly 0 in every feature, and the correlation of such near-zero
vectors is decided by a few features (MicroSplit U2OS shows +1 / -0.98 there, the other series about
0). This is a property of the authors' QC, not of MicroSplit.
""",
    "cmp_venn": """
**What this shows.** Fig 4A: features kept in both cell lines. Published: 428 shared (310 only
U2OS, 226 only HepG2); on B1001 the published wells share 415, Original (subset) 635 and MicroSplit
(subset) 579 (each series keeps more features on one plate). Compounds that pass all filters in both
cell lines: 564 published; on B1001 14 (published wells), 7 (Original subset), 4 (MicroSplit).
""",
    "cmp_pairing": """
**What this shows.** Fig 4E: does a compound look alike in U2OS and HepG2? Published 25.9 %; ours
23.9 % with seed 0 (seeds 0–9: 23.4–26.4 %). On B1001 the numbers rest on 14, 7 and 4 compounds:
28.6 % (2 of 7 in Original (subset); 4 of 14 in the published wells) and 0 % for MicroSplit (0 of
4). Category (b): too few compounds to compare the series.
""",
})

# ====================================================================== key figures


def key_figures_notebook():
    return [
        md('''
# cpg0036 — key figures, three-way

Fig 3A and Fig 3B of Wolff et al. 2025 for Original (full), Original (subset) and MicroSplit (subset).
The subsets image 4 of the 9 fields per well, so their counts are about 4/9 of a whole well; "scaled" multiplies them by 9/4.
'''),
        code('''
import sys
from pathlib import Path
import pandas as pd
import plotly.io as pio

_here = Path.cwd()
while not (_here / "three_way_cpg0036.py").exists() and _here != _here.parent:
    _here = _here.parent
sys.path.insert(0, str(_here))
import three_way_cpg0036 as tw
from three_way_cpg0036 import FULL, SUBSET, PREDICTED, label
from cellpaintmono.plotting import figure_style as ns

pio.renderers.default = "notebook_connected"
SERIES3 = [FULL, SUBSET, PREDICTED]
'''),
        md('''
## Cell counts per well

Not saved by `CellNumber_3way.ipynb`, so recomputed here from the same `_norm.csv` files (count column only, under a minute).
'''),
        code('''
COLS = ["Metadata_EOS", "Metadata_Batch", "Metadata_Plate", "Metadata_Well", "Metadata_Object_Count"]
parts = []
for series in SERIES3:
    for dataset in tw.DATASETS:
        df = pd.read_csv(tw.latest(tw.INPUT_PATH[series], f"{dataset}_norm.csv"), usecols=COLS)[COLS]
        parts.append(df.assign(series=series, dataset=dataset))
counts = pd.concat(parts, ignore_index=True)
counts["cells"] = counts["Metadata_Object_Count"].astype(float)
scaled = counts.copy()
sub = scaled["series"].isin([SUBSET, PREDICTED])
scaled.loc[sub, "cells"] *= tw.SCALE

medians = pd.concat({"as measured": counts.groupby(["series", "dataset"])["cells"].median(),
                     "scaled x 9/4": scaled.groupby(["series", "dataset"])["cells"].median()})
medians.unstack("dataset")[tw.DATASETS].reindex(SERIES3, level="series").rename(index=label, level="series").round(1)
'''),
        md('''
## Fig 3A — cells per well, as measured

Computed in `CellNumber_3way.ipynb` (section 4).
Median cells per well, U2OS / FMP / IMTM / MEDINA / USC: Original (full) 691 / 863 / 1,293 / 1,659 / 1,455;
Original (subset) 298 / 359 / 517 / 628 / 603; MicroSplit (subset) 293 / 369 / 537 / 618 / 603.
The subsets sit below half the full counts because they image 4 of 9 fields; the orange and blue outlines nearly overlap.
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 70
XMAX = 3500          # cells; wells above it are drawn in the last bin
YMAX = None          # % of wells; None = automatic
SHOW = [FULL, SUBSET, PREDICTED]

fig = tw.cell_number_histograms(counts, "Cells per well (Fig 3A), as measured", series=SHOW, xmax=XMAX)
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM))
ns.legend_below(fig, below_mm=15, height_mm=HEIGHT_MM)
if YMAX is not None:
    fig.update_yaxes(range=[0, YMAX])
fig.show()
'''),
        md('''
## Fig 3A — cells per well, scaled to a whole well

Computed in `CellNumber_3way.ipynb` (section 4); subsets multiplied by 9/4.
Scaled medians, U2OS / FMP / IMTM / MEDINA / USC: Original (subset) 671 / 808 / 1,163 / 1,413 / 1,357;
MicroSplit (subset) 659 / 829 / 1,207 / 1,389 / 1,356; Original (full) 691 / 863 / 1,293 / 1,659 / 1,455.
Scaled, the subsets come within 3–15 % of Original (full); the largest gap is MEDINA (1,413 vs 1,659).
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 70
XMAX = 3500
YMAX = None
SHOW = [FULL, SUBSET, PREDICTED]

fig = tw.cell_number_histograms(scaled, "Cells per well (Fig 3A), subsets scaled x 9/4 to a whole well",
                                series=SHOW, xmax=XMAX)
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM))
ns.legend_below(fig, below_mm=15, height_mm=HEIGHT_MM)
if YMAX is not None:
    fig.update_yaxes(range=[0, YMAX])
fig.show()
'''),
        md('''
## Fig 3B — cells per well of the control wells

Computed in `CellNumber_3way.ipynb` (section 5). DMSO has the most cells, tetrandrine fewer, nocodazole the fewest, in all three series.
Scaled median DMSO counts, Original (full) / Original (subset) / MicroSplit (subset): FMP HepG2 920 / 920 / 936, IMTM 1,393 / 1,322 / 1,366,
MEDINA 1,756 / 1,473 / 1,468, USC 1,240 / 1,439 / 1,374, U2OS 653 / 691 / 690.
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 75
SCALED = True        # False = subsets as measured
YMAX = None          # cells per well; None = automatic
MARKER_SIZE = 1.5    # outlier points
SHOW = [FULL, SUBSET, PREDICTED]

data = scaled if SCALED else counts
title = "Cells per well of the control wells (Fig 3B), " + ("subsets scaled x 9/4" if SCALED else "as measured")
fig = tw.control_boxes(data, title, series=SHOW)
fig.update_traces(marker_size=MARKER_SIZE)
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM))
ns.legend_below(fig, below_mm=19, height_mm=HEIGHT_MM)
if YMAX is not None:
    fig.update_yaxes(range=[0, YMAX])
fig.show()

ctrl = data[data["Metadata_EOS"].isin(["DMSO", "Tetrandrine", "Nocodazole"])]
(ctrl.groupby(["dataset", "Metadata_EOS", "series"])["cells"].median().round(0)
     .unstack("series")[SHOW].rename(columns=label))
'''),
    ]


NOTEBOOKS = {
    "CellNumber_3way.ipynb": cellnumber_notebook,
    "Revision/CrossSiteComparison/cross_site_comparison_3way.ipynb": crosssite_notebook,
    "Analysis_FMP/3_Feature-Selection_Filters_3way.ipynb": lambda: fs_notebook(
        ["FMP_U2OS", "FMP_HepG2"], "Analysis_FMP/3_Feature-Selection_Filters.ipynb",
        ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration"],
        ["Metadata_EOS", "Metadata_Plate", "Metadata_Concentration", "Metadata_Partner"]),
    **{f"Analysis_{site}/3_Feature-Selection_Filters_{site}_HepG2_3way.ipynb": (lambda site=site: fs_notebook(
        [f"{site}_HepG2"], f"Analysis_{site}/3_Feature-Selection_Filters_{site}_HepG2.ipynb",
        ["Metadata_EOS", "Metadata_Plate"], ["Metadata_EOS", "Metadata_Plate", "Metadata_Partner"]))
       for site in ["IMTM", "MEDINA", "USC"]},
    "Revision/Correlation_PosControls/Correlation_PosControls_3way.ipynb": poscontrols_notebook,
    "Analysis_FMP/4_Comparison_Cell_Lines_3way.ipynb": comparison_notebook,
}


def to_notebook(cells):
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3 (cpm-cpg0036)", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"c{i:02d}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    return nb


def write(name, cells):
    path = HERE / name
    path.write_text(json.dumps(to_notebook(cells), indent=1, ensure_ascii=False) + "\n")
    print("wrote", path)


def refresh_notes(name, cells):
    """Replace the markdown cells of an executed notebook, keeping outputs; refuses if code changed."""
    path = HERE / name
    old = json.loads(path.read_text())
    new = to_notebook(cells)
    if len(old["cells"]) != len(new["cells"]):
        raise SystemExit(f"{name}: cell count changed; rebuild and re-run")
    for o, n in zip(old["cells"], new["cells"]):
        if o["cell_type"] != n["cell_type"] or (o["cell_type"] == "code" and o["source"] != n["source"]):
            raise SystemExit(f"{name}: code changed in cell {n['id']}; rebuild and re-run")
        if o["cell_type"] == "markdown":
            o["source"], o["metadata"] = n["source"], n["metadata"]
    path.write_text(json.dumps(old, indent=1, ensure_ascii=False) + "\n")
    print("notes refreshed", path)


if __name__ == "__main__":
    if "--key" in sys.argv:
        write("key_figures.ipynb", key_figures_notebook())
        sys.exit()
    only = [a for a in sys.argv[1:] if a.endswith(".ipynb")]
    for name, make in NOTEBOOKS.items():
        if only and name not in only:
            continue
        if "--notes" in sys.argv:
            refresh_notes(name, make())
        else:
            write(name, make())
