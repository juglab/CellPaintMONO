"""Write the cpg0029 three-way notebooks (plain Python, no dependencies).

    python build_3way_notebooks.py [name ...]              main *_3way notebooks (default: all nine)
    python build_3way_notebooks.py --own-features name ...  an *_3way_own_features notebook
    python build_3way_notebooks.py --key-figures           key_figures.ipynb

Writing a notebook clears its outputs. Run the notebooks with the cpm-cpg0029 kernel.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


SETUP = '''
#importing necessary modules (the authors' imports, unchanged)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import seaborn as sns
import copairs
import pycytominer
from copairs.map import average_precision
from copairs.map import mean_average_precision
from utils import *

# CellPaintMONO: three-way helpers (series paths, phase rule on the subsets, figures)
import contextlib
import plotly.io as pio
import three_way_cpg0029 as tw
from cellpaintmono.plotting.three_way import SERIES_ORDER, label
from cellpaintmono.plotting import figure_style as ns
pio.renderers.default = "notebook_connected"
pd.set_option("display.max_rows", 200, "display.max_colwidth", 80)

@contextlib.contextmanager
def no_show():
    """The authors' copairs function ends with fig.show() of a 4000 x 2500 px violin plot of one
    series; the three-way figure below replaces it, so its display is switched off (display only)."""
    show = go.Figure.show
    go.Figure.show = lambda *a, **k: None
    try:
        yield
    finally:
        go.Figure.show = show
'''

SERIES_MD = '''
**Series** (colours from the 2026_10_27 figure style):

| Series | Profiles |
|---|---|
| Original (full), green | the published profiles: Gallery `_normalized_feature_select_negcon_batch` (BR00122249: the authors' `_wo_phasefeatures` file); 90 compounds + 24 DMSO wells, 9 fields per well |
| Original (subset), orange | our PROFILING step on the raw images of the subset: 30 compounds (all 4 wells) + 12 DMSO wells, 4 of 9 fields per well |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields |

The subsets were profiled with the authors' own recipe settings
(`configs/profiling/cpg0029/`, from broadinstitute/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad),
in their pycytominer (commit 36241269). That setup reproduces the published feature selection
exactly (Batch1: 676 of 676 features, difference 0). BR00122249 then gets the authors'
phase rule (`Analysis_redo.ipynb` cells 7–14, `utils.phase_removal_and_feature_selection`), as
for the published file. Our CellProfiler measures no Phase channel, so for the subsets the
rule only re-runs the feature selection.
'''


def activity_notebook():
    cells = [
        md('''
# cpg0029 — Phenotypic activity, three-way (Fig 4A, 4B)

The authors' `notebooks/PhenotypicActivity.ipynb` (Sivagurunathan et al. 2025), run on three
series instead of one. Analysis: the authors' `copairs_batches_newerversion` with
`negdiffby_parameters=['Metadata_control_type']` (mAP of each compound against DMSO), unchanged.
Changed: which files are read (one folder per series), and the figures, which are redrawn with
the three series side by side in the 2026_10_27 Nature Methods style. Before the mAP, a
feature-selection check compares the features each series kept.
'''),
        md(SERIES_MD),
        code(SETUP),
        md('''
## 1. Inputs

Every series gets its own folder with the authors' file names (their copairs function writes
its results next to its inputs). The table lists where each file comes from.
'''),
        code('''
inputs = tw.prepare_inputs(phase_removal_and_feature_selection)
inputs
'''),
        md('''
## 2. Feature-selection check

Each series ran the authors' feature selection on its own data. The expectation is that
Original (subset) and MicroSplit (subset) keep (nearly) the same features; differences are
listed with the rule that removed each feature in each series. Comparisons with Original (full)
count only features the subsets measure at all (`measurable`): features of channels we did not
image (Phase) or that our CellProfiler does not compute are listed separately.

Rules (pycytominer `feature_select`): `variance_threshold` (almost no variation),
`correlation_threshold` (a near-copy of another feature, Pearson r > 0.9; one feature of each
correlated group is kept, so a small change in the data can swap which one), `drop_na_columns`
(missing values), `blocklist` (fixed list of unreliable features). In the recipe's pycytominer
(36241269) each rule sees all features and a feature can be listed under several rules; in the
phase rule's pycytominer (1.1.0, BR00122249) rules run in order and each feature is listed under
the first rule that removed it.
'''),
        code('''
import importlib.util
spec = importlib.util.spec_from_file_location("pycytominer_step", tw.REPO / "bin" / "pycytominer_step.py")
step = importlib.util.module_from_spec(spec); spec.loader.exec_module(step)

def phase_rule_dropped(series):
    """Which rule removed each feature in the phase rule's feature selection (BR00122249)."""
    batch = tw.PLATES[tw.PHASE_PLATE][0]
    df = pd.read_csv(tw.PROFILES / series / batch / tw.PHASE_PLATE / f"{tw.PHASE_PLATE}_normalized_negcon.csv.gz")
    df = df[[c for c in df.columns if "Phase" not in c]]
    ops = ['variance_threshold', 'correlation_threshold', 'drop_na_columns', 'blocklist']
    # the authors' call uses pycytominer's defaults: features inferred without Image_ features
    features = pycytominer.cyto_utils.infer_cp_features(df)
    return step.dropped_by_rule(df, features, ops, {})

summary, details = [], {}
for plate, (batch, dye) in tw.PLATES.items():
    extra = ({s: phase_rule_dropped(s) for s in ["original_subset", "microsplit_predicted_subset"]}
             if plate == tw.PHASE_PLATE else None)
    result = tw.feature_selection_tables(plate, extra)
    details[dye] = result
    summary.append(result.counts.assign(dye_set=dye))
counts = pd.concat(summary).pivot(index="comparison", columns="dye_set", values="n_features")[tw.DYE_ORDER]
counts
'''),
        md('''
### Features that differ, per dye set

One row per feature that is not kept by all three series: kept yes/no per series, and the
rule(s) that removed it in each subset series.
'''),
        code('''
for dye, result in details.items():
    print(f"\\n=== {dye}: {len(result.features)} features differ; "
          f"{len(result.outside_measurable)} features of Original (full) are not measured in the subsets")
    display(result.features)
'''),
        code('''
# Features of Original (full) that the subsets do not measure, by channel and compartment
outside = [r.outside_measurable.assign(dye_set=d) for d, r in details.items() if len(r.outside_measurable)]
if outside:
    outside = pd.concat(outside)
    display(outside.groupby(["dye_set", "channel", "compartment"]).size().unstack(fill_value=0))
else:
    print("None: every feature Original (full) kept is also measured in both subsets.")
'''),
        md('''
## 3. Phenotypic activity (the authors' copairs run, per series)

`copairs_batches_newerversion` exactly as in the authors' notebook (batch_size 20000,
null_size 10000, threshold 0.05, seed 2), once per series. The mAP of a compound does not
depend on the seed; the p values do. Section 6 shows how much.
'''),
        code('''
mAP_control_dict = {}
for series in SERIES_ORDER:
    with no_show():
        _, mAP_control_dict[series] = copairs_batches_newerversion(
            tw.input_dict(series), negdiffby_parameters=['Metadata_control_type'], filename='PhenotypicActivity')
results = pd.concat([tw.read_results(s, 'PhenotypicActivity') for s in SERIES_ORDER], ignore_index=True)
results.groupby(["dataset", "series"], observed=True)["mean_average_precision"].describe()[["count", "50%", "mean"]]
'''),
        md('''
## 4. Fig 4A, three-way

Left as published: Original (full) over its 90 compounds and the DMSO group. Second figure: the
same with Original (full) restricted to the subsets' 30 compounds (+ DMSO), so all three
violins describe the same compounds.
'''),
        code('''
fig4a = tw.violin_figure(results, "Phenotypic activity (Fig 4A)")
fig4a.update_layout(width=ns.mm(180), height=ns.mm(110)); fig4a.show()
same = results[(results.series != "original_full") | results.Metadata_broad_sample.isin(tw.subset_compounds())]
fig4a_same = tw.violin_figure(same, "Phenotypic activity (Fig 4A), same 30 compounds in all series")
fig4a_same.update_layout(width=ns.mm(180), height=ns.mm(110)); fig4a_same.show()
'''),
        md('''
## 5. Fig 4B, three-way

mAP of each compound against its mechanism of action, marker area = mean cells per well (the
authors divide by 100; here the area scale is shared by all panels). One row per dye set. The
subsets image 4 of the 9 fields per well, so their wells hold about 4/9 of the cells: first as
measured, then with the subsets scaled to a whole well (× 9/4).
'''),
        code('''
moa_metadata = pd.read_csv('/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis/copairs_csv/LC00009948_MoA_Common_Names.csv')
for scaled in (False, True):
    counts_ = pd.concat([tw.cell_counts(s, scaled=scaled) for s in SERIES_ORDER], ignore_index=True)
    note = ("Marker area: mean cells per well, subsets scaled × 9/4 to a whole well" if scaled
            else "Marker area: mean cells per well, as measured (subsets: 4 of 9 fields)")
    fig4b = tw.per_compound_figure(results, counts_, moa_metadata, "Phenotypic activity per compound (Fig 4B)", note)
    fig4b.update_layout(width=ns.mm(180), height=ns.mm(225)); fig4b.show()
'''),
        md('''
## 6. Fraction of compounds retrieved, and the seed

Percent of compounds (and the DMSO group) with corrected p below 0.05: with the authors' seed (2), and the
range over seeds 0–9 (same per-compound mAP, different random null). A difference between series
smaller than that range is not a difference.
'''),
        code('''
spread = pd.concat([tw.seed_spread(s, 'PhenotypicActivity') for s in SERIES_ORDER], ignore_index=True)
display(tw.retrieved_table(spread, results))
print("Same compounds in all series (Original (full) restricted to the subsets' compounds):")
display(tw.same_compounds_table(results))
'''),
        md('''
## 7. Cells per well

Mean cells per well of each compound (and DMSO), per series: as measured, and with the subsets
scaled to a whole well (× 9/4).
'''),
        code('''
fig_counts = tw.distribution_figure(
    {"As measured": pd.concat([tw.cell_counts(s) for s in SERIES_ORDER]),
     "Subsets scaled to a whole well (× 9/4)": pd.concat([tw.cell_counts(s, scaled=True) for s in SERIES_ORDER])},
    "Mean cells per well per compound")
fig_counts.update_layout(width=ns.mm(180), height=ns.mm(100)); fig_counts.show()
'''),
    ]
    return cells


def distinctiveness_notebook():
    return [
        md('''
# cpg0029 — Phenotypic distinctiveness, three-way (Fig 5A, 5B)

The authors' `notebooks/PhenotypicDistinctiveness.ipynb`, run on three series. Analysis: the
authors' `copairs_batches_newerversion` with
`negdiffby_parameters=['Metadata_broad_sample', 'Metadata_MoA']` (mAP of each compound against
the other compounds, excluding compounds of the same MoA; DMSO wells left out), unchanged.
Inputs and the feature-selection check: see `PhenotypicActivity_3way.ipynb` (run it first; it
lays out the inputs).
'''),
        md(SERIES_MD),
        code(SETUP),
        code('''
mAP_treatment_dict = {}
for series in SERIES_ORDER:
    with no_show():
        _, mAP_treatment_dict[series] = copairs_batches_newerversion(
            tw.input_dict(series), negdiffby_parameters=['Metadata_broad_sample', 'Metadata_MoA'], filename='Distinctiveness')
results = pd.concat([tw.read_results(s, 'Distinctiveness') for s in SERIES_ORDER], ignore_index=True)
results.groupby(["dataset", "series"], observed=True)["mean_average_precision"].describe()[["count", "50%", "mean"]]
'''),
        md('## Fig 5A, three-way (as published, and with the same 30 compounds in all series)'),
        code('''
fig5a = tw.violin_figure(results, "Phenotypic distinctiveness (Fig 5A)")
fig5a.update_layout(width=ns.mm(180), height=ns.mm(110)); fig5a.show()
same = results[(results.series != "original_full") | results.Metadata_broad_sample.isin(tw.subset_compounds())]
fig5a_same = tw.violin_figure(same, "Phenotypic distinctiveness (Fig 5A), same 30 compounds in all series")
fig5a_same.update_layout(width=ns.mm(180), height=ns.mm(110)); fig5a_same.show()
'''),
        md('## Fig 5B, three-way (marker area as measured, then subsets scaled × 9/4)'),
        code('''
moa_metadata = pd.read_csv('/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis/copairs_csv/LC00009948_MoA_Common_Names.csv')
for scaled in (False, True):
    counts_ = pd.concat([tw.cell_counts(s, scaled=scaled) for s in SERIES_ORDER], ignore_index=True)
    note = ("Marker area: mean cells per well, subsets scaled × 9/4 to a whole well" if scaled
            else "Marker area: mean cells per well, as measured (subsets: 4 of 9 fields)")
    fig5b = tw.per_compound_figure(results, counts_, moa_metadata, "Phenotypic distinctiveness per compound (Fig 5B)", note)
    fig5b.update_layout(width=ns.mm(180), height=ns.mm(225)); fig5b.show()
'''),
        md('## Fraction of compounds retrieved (seed 2, and range over seeds 0–9)'),
        code('''
spread = pd.concat([tw.seed_spread(s, 'Distinctiveness') for s in SERIES_ORDER], ignore_index=True)
display(tw.retrieved_table(spread, results))
print("Same compounds in all series (Original (full) restricted to the subsets' compounds):")
display(tw.same_compounds_table(results))
'''),
    ]


# ================================================================== second set of notebooks
# NOTES: plain-language summaries; numbers copied from the executed notebooks (fixed seeds).

NOTES = {
    "fig8": """
## In plain words (Fig 8)

Each dot is one compound. Across: how clearly Standard CP picks it out (mAP); up: the same on cells
that were first imaged live with ChromaLive and then stained with Standard CP. Dots on the dashed
diagonal mean "both protocols see this compound equally well". r² says how well one straight line
explains the dots (1 = perfectly).

| r² | Original (full), 90 compounds | Original (full), same 30 | Original (subset), 30 | MicroSplit (subset), 30 |
|---|---|---|---|---|
| Activity (8A) | 0.835 (paper 0.835) | 0.809 | 0.643 | 0.485 |
| Distinctiveness (8B) | 0.560 (paper 0.559) | 0.481 | 0.695 | 0.396 |

- Compounds whose mAP differs by 0.3 or more between the two protocols (filled dots): activity 7 of
  90 (full), 3 of 30 (Original subset), 7 of 30 (MicroSplit); distinctiveness 20 of 90, 5 of 30, 9 of 30.
- On the raw subset images the two protocols agree about as well as in the full data (activity a
  little less, distinctiveness more). On the MicroSplit predictions they agree less: MicroSplit lowers
  the mAP on the ChromaLive-exposed plate (median activity 0.73 against 0.97 for the raw subset images),
  so dots fall below the diagonal.
- With 30 dots instead of 90, one or two far-off compounds move r² a lot; mAP and r² do not depend on
  a random seed.
""",
    "supp7": """
## In plain words (Supp Fig 7)

Same plot as Fig 8, Standard CP against each other dye set. r²:

| Comparison | Original (full) | Original (full), same 30 | Original (subset) | MicroSplit (subset) |
|---|---|---|---|---|
| Activity: CP + MitoBrilliant | 0.856 | 0.808 | 0.672 | 0.588 |
| Activity: CP + Phalloidin 400LS | 0.822 | 0.883 | 0.579 | 0.762 |
| Activity: ChromaLive + Hoechst | 0.423 (paper 0.422) | 0.479 | 0.377 | 0.427 |
| Distinctiveness: CP + MitoBrilliant | 0.727 | 0.828 | 0.877 | 0.736 |
| Distinctiveness: CP + Phalloidin 400LS | 0.727 | 0.680 | 0.793 | 0.541 |
| Distinctiveness: ChromaLive + Hoechst | 0.302 (paper 0.302) | 0.312 | 0.281 | 0.585 |

- The paper's message, "MitoBrilliant and Phalloidin 400LS give nearly the same answers as Standard CP,
  ChromaLive + Hoechst clearly different ones", holds in Original (subset) for both measures.
- MicroSplit (subset) keeps it for activity (0.59 and 0.76 against 0.43), but not for distinctiveness:
  there ChromaLive + Hoechst (0.585) agrees with Standard CP better than Phalloidin 400LS does (0.541).
- With 30 compounds r² moves a lot with a few compounds (compare the full data's own 90 vs 30
  compound values: 0.856 vs 0.808, 0.727 vs 0.828).
""",
    "moa_activity": """
## In plain words (Supp Fig 2)

Each panel is one drug mechanism (MoA); the dots are its compounds' activity mAP in the five dye sets,
the three series side by side. Most compounds sit at or near 1 (clearly active) in every series.

- Original (subset) against Original (full), same compound: half of the compounds differ by at most
  0.00–0.01 on the three Standard CP-type plates, 0.06 on Standard CP after ChromaLive and 0.08 on
  ChromaLive + Hoechst. Compounds off by 0.3 or more (of 30): 1, 2, 6, 1, 0 (dye sets in the order of
  the figure).
- MicroSplit (subset) against Original (full): median difference 0.01, 0.00, 0.05, 0.08, 0.07;
  off by 0.3 or more: 1, 4, 2, 4, 0.
- MicroSplit against the raw subset images: off by 0.3 or more in 0, 1, 1, 2, 0 compounds; the
  largest gap is on Standard CP after ChromaLive (median difference 0.12), the plate where MicroSplit
  lowers activity most (Fig 4).
""",
    "moa_distinctiveness": """
## In plain words (Supp Fig 4)

Same layout for distinctiveness (how well a compound is told apart from the other compounds). These
values move more between series than activity does: in the subsets each compound is compared with 29
other compounds instead of 89, so the task itself is different.

- Median difference per compound, Original (subset) vs Original (full): 0.05–0.13 across dye sets;
  MicroSplit (subset) vs Original (full): 0.08–0.10; MicroSplit vs Original (subset): 0.04–0.14.
- Compounds off by 0.3 or more (of 30), dye sets in figure order: Original (subset) vs full 6, 5, 3,
  2, 4; MicroSplit vs full 4, 5, 5, 4, 2; MicroSplit vs Original (subset) 6, 4, 8, 7, 3.
- So for distinctiveness MicroSplit is about as far from the raw subset images as both subsets are
  from the full data; the largest gaps are on Phalloidin 400LS and Standard CP after ChromaLive.
""",
    "supp3": """
## In plain words (Supp Fig 3)

How many compounds count as "detected" (corrected p below the threshold) when the threshold gets
stricter. Percent of each series' own compounds (90 or 30; the DMSO group row is not counted,
D-29-1 in `docs/downstream_deviations.md`); numbers with seed 2, the bands show seeds 0–9.

| p < 0.05 | Standard CP | CP + MitoBrilliant | CP + Phalloidin 400LS | Std CP after ChromaLive | ChromaLive + Hoechst |
|---|---|---|---|---|---|
| Activity: Original (full) | 66.7 | 67.8 | 63.3 | 65.6 | 63.3 |
| Activity: Original (full), same 30 | 66.7 | 70.0 | 63.3 | 70.0 | 53.3 |
| Activity: Original (subset) | 70.0 | 63.3 | 70.0 | 66.7 | 36.7 |
| Activity: MicroSplit (subset) | 66.7 | 66.7 | 66.7 | 43.3 | 43.3 |
| Distinctiveness: Original (full) | 73.3 | 70.0 | 72.2 | 68.9 | 78.9 |
| Distinctiveness: Original (full), same 30 | 83.3 | 66.7 | 66.7 | 73.3 | 63.3 |
| Distinctiveness: Original (subset) | 80.0 | 66.7 | 76.7 | 66.7 | 36.7 |
| Distinctiveness: MicroSplit (subset) | 70.0 | 66.7 | 66.7 | 60.0 | 40.0 |

- The three Standard CP-type plates look alike in all series. Two clear differences: ChromaLive +
  Hoechst drops to about 37–43 % in both subsets (full data 53–79 %), so that is the subset (12 DMSO
  wells, 4 of 9 fields), not MicroSplit; and on Standard CP after ChromaLive MicroSplit alone drops
  (activity 43 % against 67 %; at p < 0.001 only 13 % against 47 %).
- The seed matters at the strict thresholds: in the subsets one compound is 3.3 points, and at
  p < 0.001 the range over seeds 0–9 reaches 13 points (Original (subset), Standard CP after
  ChromaLive, distinctiveness: 27–40 %) and 23 points (MicroSplit (subset), MitoBrilliant,
  distinctiveness: 40–63 %). At p < 0.05 it is at most 7 points.
- With the authors' function unchanged (÷ 90) the subsets show a third of these values (e.g. Standard
  CP activity 23.3 %); that is the fixed 90 in their code, not a result.
- Our Original (full) activity panel differs from the paper's by up to 4.5 points, because the
  authors' published `_wrt_Control_woNAN` p values cannot be remade exactly (`REPRODUCTION_CHECK.md`
  3.2); the published-file table above reproduces their `fraction_retreived.csv`.
- All notebooks now give these percentages of the compounds only (before 2026-12-16 the
  `PhenotypicActivity_3way` tables divided by 31 or 91 rows including the DMSO group).
""",
    "counts": """
## In plain words (Supp Table 2)

Cells counted in each well. The subsets image 4 of the 9 fields of a well, so they should count
4/9 = 0.444 of the cells of the full data.

- Original (full) equals the published Supp Table 2 exactly (all 384 wells, difference 0); smallest
  and largest wells 58–4746 (Standard CP), 42–4882, 40–4624, 84–4529, 236–4791.
- Same well, subset against full: Pearson r 0.993–0.997 on every plate for both subsets. The median
  ratio is 0.441–0.445 for Original (subset), right at 4/9, and 0.433–0.438 for MicroSplit (subset):
  CellProfiler finds about 1–2 % fewer cells on the MicroSplit predictions than on the raw images.
- The difference is largest in nearly empty wells: the smallest MitoBrilliant well has 17 cells in
  Original (subset), 9 in MicroSplit (subset) (× 9/4: 38 and 20; full data 42).
- Scaled × 9/4, the subsets' plate maps look like the full plate's at the same wells.
""",
    "supp9": """
## In plain words (Supp Fig 9)

Distinctiveness asks whether a compound can be told apart from other compounds. The paper leaves out
compounds with the same mechanism (MoA) when doing this (lower halves; the Fig 5 setting) and shows
that keeping them changes little (upper halves).

| Median mAP, left out / kept | Standard CP | CP + MitoBrilliant | CP + Phalloidin 400LS | Std CP after ChromaLive | ChromaLive + Hoechst |
|---|---|---|---|---|---|
| Original (full) | 0.36 / 0.36 | 0.37 / 0.37 | 0.46 / 0.37 | 0.32 / 0.32 | 0.26 / 0.26 |
| Original (full), same 30 | 0.51 / 0.46 | 0.46 / 0.46 | 0.50 / 0.50 | 0.47 / 0.46 | 0.24 / 0.24 |
| Original (subset) | 0.63 / 0.63 | 0.67 / 0.67 | 0.64 / 0.64 | 0.45 / 0.45 | 0.24 / 0.24 |
| MicroSplit (subset) | 0.51 / 0.51 | 0.65 / 0.65 | 0.36 / 0.36 | 0.29 / 0.29 | 0.25 / 0.25 |

- In the subsets the choice makes almost no difference: only 4 of their 26 MoAs have two compounds,
  so only 8 compounds can change at all; the share of compounds with p < 0.05 moves by at most
  7 points (Original (subset), Standard CP: 80 % to 73 %).
- The subsets' distinctiveness is higher than the full data's (e.g. Standard CP 0.63 and 0.51 against
  0.36): each compound is compared with 29 others instead of 89, and the 30 subset compounds are also
  more distinct in the full data (0.51).
- MicroSplit (subset) is lower than Original (subset) on Phalloidin 400LS (0.36 vs 0.64) and Standard
  CP after ChromaLive (0.29 vs 0.45), as in Fig 5.
""",
}

ROOT_UTILS = """
# CellPaintMONO: the authors' older root utils.py (Analysis_redo.ipynb's copairs function, mAP='Control'),
# loaded under another name because notebooks/utils.py is already imported as `utils`
import importlib.util
_spec = importlib.util.spec_from_file_location("root_utils", "repo_root/utils.py")
root_utils = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(root_utils)
"""

RESULTS_NOTE = """
**Inputs:** the copairs results that `PhenotypicActivity_3way.ipynb` and
`PhenotypicDistinctiveness_3way.ipynb` wrote for each series (run those first), read with the
authors' `cell_count_norm_colorscheme`, unchanged. Original (full) = the published profiles run
through the authors' code: its result files equal the published ones (`REPRODUCTION_CHECK.md`).
"""


def comparison_cells(pairs_by_metric, fig_name, paper_r2):
    """Cells shared by the Fig 8 and Supp Fig 7 notebooks."""
    return [
        md(SERIES_MD),
        code(SETUP),
        md(RESULTS_NOTE),
        md("## 1. The authors' tables (mAP of each compound in each dye set), per series"),
        code("""
df_controls, df_treatment = {}, {}
for series in SERIES_ORDER:
    result_csv, aggregate_files_dict = tw.result_dicts(series, 'PhenotypicActivity')
    moA_control_plot, df_controls[series] = cell_count_norm_colorscheme(result_csv, aggregate_files_dict)
    result_csv_trmts, aggregate_files_trmt = tw.result_dicts(series, 'Distinctiveness')
    mAP_treatment_plot_colorscheme, df_treatment[series] = cell_count_norm_colorscheme(result_csv_trmts, aggregate_files_trmt)
pd.DataFrame({label(s): [len(df_controls[s]), len(df_treatment[s])] for s in SERIES_ORDER},
             index=["compounds, activity", "compounds, distinctiveness"])
"""),
        md(f"""
## 2. r² of the trend line ({fig_name})

The authors' `scatter_plot_comparison_colorblack_trendline` (plotly OLS, `trendline_scope="overall"`),
called unchanged on each series; r² read from its fit. The column "Original (full), same 30
compounds" counts Original (full) over the subsets' 30 compounds only, so it compares like with
like. Paper: {paper_r2}. mAP does not depend on a random seed, so neither does r² (no seed spread).
"""),
        code(f"""
pairs_by_metric = {pairs_by_metric!r}
r2 = {{}}
for metric, frames in [("Activity", df_controls), ("Distinctiveness", df_treatment)]:
    r2[metric] = tw.r2_table(frames, pairs_by_metric[metric], scatter_plot_comparison_colorblack_trendline)
    print(metric); display(r2[metric])
"""),
        md(f"## 3. {fig_name}, three-way"),
        code("""
for metric, frames in [("Activity", df_controls), ("Distinctiveness", df_treatment)]:
    rows = [dict(frames=frames, a=a, b=b, metric=metric, r2=r2[metric].loc[f"{a} vs {b}"])
            for a, b in pairs_by_metric[metric]]
    fig = tw.dye_comparison_figure(rows, f"Phenotypic {metric.lower()}: mAP per compound in two dye sets")
    fig.show()
"""),
        md("""
## 4. Compounds that differ a lot between the two dye sets

The authors colour the compounds whose mAP differs by at least a cutoff and label them with their
MoA (0.3 in the trend-line plot). Counted per series (subsets 30 compounds, full data 90).
"""),
        code("""
for metric, frames in [("Activity", df_controls), ("Distinctiveness", df_treatment)]:
    print(metric); display(tw.big_differences(frames, pairs_by_metric[metric]))
"""),
    ]


def comparison_notebook():
    pairs = {"Activity": [("Standard CP", "Standard CP (exposed to ChromaLive)")],
             "Distinctiveness": [("Standard CP", "Standard CP (exposed to ChromaLive)")]}
    cells = [md("""
# cpg0029 — Comparison of dye sets, three-way (Fig 8A, 8B)

The authors' `notebooks/ComparisonOfDyeSets.ipynb`: mAP of each compound with Standard CP against
Standard CP on cells first imaged live with ChromaLive, for phenotypic activity (8A) and
distinctiveness (8B), with an OLS trend line. Their functions `cell_count_norm_colorscheme` and
`scatter_plot_comparison_colorblack_trendline` are called unchanged, once per series; the figure is
redrawn with the three series side by side.
""")]
    cells += comparison_cells(pairs, "Fig 8", "r² 0.835 (activity), 0.559 (distinctiveness)")
    cells.append(md(NOTES.get("fig8", "")))
    return cells


def comparison_supp_notebook():
    others = ["CP + MitoBrilliant", "CP + Phenovue phalloidin 400LS", "ChromaLive + Hoechst"]
    pairs = {m: [("Standard CP", o) for o in others] for m in ["Activity", "Distinctiveness"]}
    cells = [md("""
# cpg0029 — Comparison of dye sets, supplementary, three-way (Supp Fig 7A–F)

The authors' `notebooks/ComparisonOfDyeSets_supplementary.ipynb`: Standard CP against each of
CP + MitoBrilliant, CP + Phenovue phalloidin 400LS and ChromaLive + Hoechst, mAP per compound, for
activity (A–C) and distinctiveness (D–F). Same functions as Fig 8, unchanged, once per series.
""")]
    cells += comparison_cells(pairs, "Supp Fig 7",
                              "activity r² > 0.8, > 0.8, 0.422; distinctiveness > 0.7, > 0.7, 0.302 "
                              "(our A3 re-run of the published data: 0.856, 0.822, 0.423; 0.727, 0.727, 0.302)")
    cells.append(md(NOTES.get("supp7", "")))
    return cells


def moa_notebook(metric):
    activity = metric == "PhenotypicActivity"
    fig = "Supp Fig 2" if activity else "Supp Fig 4"
    what = "activity" if activity else "distinctiveness"
    filename = "PhenotypicActivity" if activity else "Distinctiveness"
    var = "df_controls" if activity else "df_treatment"
    return [
        md(f"""
# cpg0029 — mAP of individual compounds, phenotypic {what}, three-way ({fig})

The authors' `notebooks/mAP_of_individual_compounds{'' if activity else '_PhenotypicDistinctiveness'}.ipynb`:
one panel per mechanism of action (MoA), the mAP of each of its compounds in each of the five dye
sets. Their `cell_count_norm_colorscheme` and `plot_precision_values_dyeset` are called unchanged,
per series.

**Category (b):** `plot_precision_values_dyeset` draws a fixed 10 × 5 grid for the 47 MoAs of the
full plate. The subsets have 30 compounds in 26 MoAs, so for them the grid repeats the last MoA in
the unused cells. The function's per-MoA tables (`plot_dict`) are still right; the three-way
figure is drawn from the same numbers, and the authors' own figure is not shown.
"""),
        md(SERIES_MD),
        code(SETUP),
        md(RESULTS_NOTE),
        code(f"""
{var}, plot_dict = {{}}, {{}}
for series in SERIES_ORDER:
    result_csv, aggregate_files = tw.result_dicts(series, '{filename}')
    _, {var}[series] = cell_count_norm_colorscheme(result_csv, aggregate_files)
    list_of_MoA = {var}[series]['MoA'].drop_duplicates()
    print(label(series), ': compounds', len({var}[series]), ', MoAs', len(list_of_MoA), ', unique', list_of_MoA.nunique())
    # the authors' call, unchanged (their rename_columns has no effect: the columns are already renamed)
    plot, plot_dict[series] = plot_precision_values_dyeset({var}[series], list_of_MoA, rename_columns={{'mean_average_precisionStandard CP':'Standard CP', 'mean_average_precisionCP + MitoBrilliant':'CP + MitoBrilliant', 'mean_average_precisionCP + Phenovue phalloidin 400LS':'CP + Phenovue phalloidin 400LS', 'mean_average_precisionStandard_CP (exposed to ChromaLive)':'Standard_CP (exposed to ChromaLive)', 'mean_average_precisionChromaLive + Hoechst':'ChromaLive + Hoechst'}})
"""),
        md("""
Check: the authors' per-MoA tables (`plot_dict`) hold the same values as the long table the figure
below is drawn from.
"""),
        code(f"""
long = tw.moa_long({var})
for series in SERIES_ORDER:
    mine = long[long.series == series].set_index(["MoA", "dataset", "Common Name"])["mAP"]
    theirs = []
    for moa, t in plot_dict[series].items():
        if moa in set(long.MoA):
            m = t.melt(id_vars="Dye sets", var_name="Common Name", value_name="mAP").assign(MoA=moa)
            theirs.append(m.rename(columns={{"Dye sets": "dataset"}}))
    theirs = pd.concat(theirs).set_index(["MoA", "dataset", "Common Name"])["mAP"]
    both = mine.to_frame("mine").join(theirs.to_frame("theirs"), how="outer")
    print(label(series), "| values:", len(both), "| missing on one side:", int(both.isna().any(axis=1).sum()),
          "| largest difference:", float((both.mine - both.theirs).abs().max()))
"""),
        md(f"""
## {fig}, three-way

Only the subsets' 30 compounds (26 MoAs) are drawn, for all three series, so every panel compares
the same compounds. Original (full) has 90 compounds in 47 MoAs; in these 26 MoAs it has 51
compounds: the subsets drew one of the two compounds in 22 MoAs (in one of them the full data have
only one) and both in 4. The 21 compounds not in the subsets are left out here (they are the
105 = 21 × 5 values "missing on one side" for Original (full) in the check above).
"""),
        code(f"""
fig = tw.moa_panels_figure(long, "Phenotypic {what} of each compound, by MoA ({fig})")
fig.show()
print("Dye sets:", tw.TINY_NOTE)
"""),
        md("""
## How close the subsets are to Original (full), per compound

Median absolute difference in mAP for the same compound and dye set, and how many of the 30
compounds differ by 0.3 or more. mAP does not depend on a random seed.
"""),
        code("tw.moa_agreement(long)"),
        md(NOTES.get(f"moa_{what}", "")),
    ]


def fraction_notebook():
    return [
        md("""
# cpg0029 — Fraction of compounds retrieved, three-way (Supp Fig 3)

The authors' `notebooks/FractionRetreived.ipynb`: the percent of compounds whose corrected p value
is below 0.05, 0.01, 0.005 and 0.001, for phenotypic activity and distinctiveness.

- **Activity** reads the `_wrt_Control_woNAN` result files, which the authors made with the older
  copairs function in the root `utils.py` (`copairs_batches_newerversion(..., mAP='Control')`,
  called from `Analysis_redo.ipynb`). That function is run here, unchanged, on each series. It
  keeps the DMSO wells as one more "compound".
- **Distinctiveness** reads the Fig 5 result files (from `PhenotypicDistinctiveness_3way.ipynb`).
- The authors' `different_threshold_metric` divides by a fixed **90** compounds (category b). The
  subsets have 30, so their percentages from the unchanged function are a third of the real ones.
  Shown both ways; the figure uses the series' own compound count (90 or 30), which for Original
  (full) is exactly the authors' number.
- **Randomness:** p values come from a random null (seed 2 in the authors' code). Bands in the
  figure: range over seeds 0–9.
"""),
        md(SERIES_MD),
        code(SETUP),
        code(ROOT_UTILS),
        md("## 1. Activity: the authors' older copairs run (`mAP='Control'`), per series"),
        code("""
for series in SERIES_ORDER:
    with no_show():
        root_utils.copairs_batches_newerversion(tw.input_dict(series), mAP='Control')
wrt = pd.concat([tw.read_results(s, 'wrt_Control_woNAN') for s in SERIES_ORDER], ignore_index=True)
fig4 = pd.concat([tw.read_results(s, 'PhenotypicActivity') for s in SERIES_ORDER], ignore_index=True)
check = wrt.merge(fig4, on=["series", "dataset", "Metadata_broad_sample"], suffixes=("_wrt", "_fig4"))
print("rows per series:", wrt.groupby("series").size().to_dict())
print("largest mAP difference vs the Fig 4 run:", float((check.mean_average_precision_wrt - check.mean_average_precision_fig4).abs().max()))
print("largest corrected-p difference vs the Fig 4 run:", float((check.corrected_p_value_wrt - check.corrected_p_value_fig4).abs().max()))
"""),
        md("""
The authors' published `_wrt_Control_woNAN` files give slightly different p values from any re-run
(same mAP; `REPRODUCTION_CHECK.md` 3.2, cause not found). For reference, their function on their
published files, and the repo's `fraction_retreived.csv`:
"""),
        code("""
published = {str(tw.PUBLISHED / 'copairs_csv' / 'UpdatedCopairsVersion' / (tw.fs_name(p)[:-4] + '_Aggregate_result_NegconNorm_mAP_wrt_Control_woNAN.csv')): name
             for p, (_, name) in tw.PLATES.items()}
published_threshold_df = different_threshold_metric(published, threshold_value=[0.05, 0.01, 0.005, 0.001])
display(published_threshold_df.round(1))
display(pd.read_csv(tw.PUBLISHED / 'fraction_retreived.csv'))
"""),
        md("## 2. The authors' `different_threshold_metric`, unchanged (÷ 90), per series"),
        code("""
thresholds = [0.05, 0.01, 0.005, 0.001]
combined_threshold_df, combined_threshold_trmt_df = {}, {}
for series in SERIES_ORDER:
    aggregate_files_dict = tw.result_dicts(series, 'wrt_Control_woNAN')[1]
    combined_threshold_df[series] = different_threshold_metric(aggregate_files_dict, threshold_value=thresholds)
    aggregate_files_trmt = tw.result_dicts(series, 'Distinctiveness')[1]
    combined_threshold_trmt_df[series] = different_threshold_metric(aggregate_files_trmt, threshold_value=thresholds)
    print(label(series), "| activity, then distinctiveness (% of 90)")
    display(combined_threshold_df[series].round(1)); display(combined_threshold_trmt_df[series].round(1))
"""),
        md("""
## 3. Per the series' own number of compounds, and the seed

`# CellPaintMONO:` % of each series' own compounds, n = 90 (full) or 30 (subsets), counting
compounds only (deviation D-29-1, `docs/downstream_deviations.md`). The authors' function divides by
a fixed 90 and also counts the DMSO group row when it passes, so their Original (full) values can be
one row (1.1 points) higher; their exact values are plotted as the published line in section 4.
Next to them the range over seeds 0–9, and Original (full) counted over the subsets' 30 compounds
only (same compounds; its p values from the run over all 90).
"""),
        code("""
# CellPaintMONO: % of the series' own compounds (90 or 30), DMSO group row not counted
per_n = {m: {s: tw.threshold_table(s, fn, thresholds) for s in SERIES_ORDER}
         for m, fn in [("Activity", 'wrt_Control_woNAN'), ("Distinctiveness", 'Distinctiveness')]}
spread = {"Activity": pd.concat([tw.threshold_spread(s, 'wrt_Control_woNAN', thresholds) for s in SERIES_ORDER]),
          "Distinctiveness": pd.concat([tw.threshold_spread(s, 'Distinctiveness', thresholds) for s in SERIES_ORDER])}
panels = {m: tw.fraction_long(per_n[m], spread[m]) for m in per_n}
same30 = {"Activity": tw.same30_fraction('wrt_Control_woNAN', thresholds),
          "Distinctiveness": tw.same30_fraction('Distinctiveness', thresholds)}
for m in panels:
    t = panels[m].assign(series=panels[m].series.map(label))
    t["value (seed 2) [min-max seeds 0-9]"] = (t.percent.round(1).astype(str) + " [" + t["min"].round(1).astype(str)
                                               + "-" + t["max"].round(1).astype(str) + "]")
    t = t.pivot(index=["dataset", "threshold"], columns="series", values="value (seed 2) [min-max seeds 0-9]")
    t = t[[label(s) for s in SERIES_ORDER]]
    t["Original (full), same 30 compounds"] = same30[m].set_index(["dataset", "threshold"])["percent"].round(1)
    print(m); display(t.reindex(tw.DYE_ORDER, level=0))
"""),
        md("""
## 4. Supp Fig 3, three-way

Dashed black: the published values (the authors' function on their published files, as printed in
the paper; deviation D-29-3). Solid green: our re-run of Original (full), whose activity p values
differ slightly from the published ones (`REPRODUCTION_CHECK.md` 3.2).
"""),
        code("""
published_lines = {"Activity": tw.published_threshold_long('wrt_Control_woNAN', thresholds, different_threshold_metric),
                   "Distinctiveness": tw.published_threshold_long('Distinctiveness', thresholds, different_threshold_metric)}
fig = tw.fraction_figure(panels, "Compounds retrieved at four p thresholds (Supp Fig 3)", same30, published_lines)
fig.show()
"""),
        md(NOTES.get("supp3", "")),
        md("""
## 5. The talk figure of `notebooks/Subset.ipynb`

`Subset.ipynb` (not in the paper) runs the same older `mAP='Control'` function on three plates
(Standard CP, Standard CP after ChromaLive, ChromaLive + Hoechst) and draws the activity violins.
Each plate is run on its own, so its numbers are the section 1 results of those plates: here is its
figure, three-way, without a separate notebook.
"""),
        code("""
talk = wrt[wrt.dataset.isin(["Standard CP", "Standard CP (exposed to ChromaLive)", "ChromaLive + Hoechst"])]
fig = tw.violin_figure(talk, "Phenotypic activity, older copairs function, three plates (Subset.ipynb)")
fig.update_yaxes(categoryarray=[d for d in tw.DYE_ORDER if d in set(talk.dataset)][::-1])
fig.update_layout(width=ns.mm(180), height=ns.mm(80)); fig.show()
display(talk.groupby(["dataset", "series"])["mean_average_precision"].median().unstack()[SERIES_ORDER].rename(columns=label).round(2))
"""),
    ]


CELL_COUNTS_FN = r"""
def cell_counts(input_dict={}):
     
    combined_df = pd.DataFrame()

    for i in input_dict:
            
            with open(i, 'rb') as filetype:
                if filetype.read(2) == b'\x1f\x8b':
                    df = pd.read_csv(i, compression='gzip')
                else:
                    df = pd.read_csv(i)
            subset_df = df[['Metadata_Count_Cells']]
            subset_df = subset_df.rename(columns={'Metadata_Count_Cells': input_dict[i]})
            combined_df = pd.concat([combined_df, subset_df], axis=1)
    combined_df = pd.concat([combined_df, df['Metadata_Well']], axis=1)

    return combined_df
"""


def cellcounts_notebook():
    return [
        md("""
# cpg0029 — Cell counts, three-way (Supp Table 2)

The authors' `notebooks/Cellcounts_supplementary.ipynb`: cells per well (`Metadata_Count_Cells` of
the feature-selected profiles) for each dye set, written as a table (Supp Table 2), the smallest and
largest well, and plate heat maps (not in the paper).

**Category (b):** the authors' `cell_counts` puts the five plates side by side **by row position**
and takes the well names from the last plate; BR00122246 (one well fewer) is therefore merged again
on the well name (their "plate 46" cells). Their heat-map code reshapes each column into a 16 × 24
plate, which needs all 384 wells; the subsets have 132 (131 on BR00122246). The table code runs
unchanged (with a check that the row order is the same on every plate); the heat maps are redrawn
the way the authors' own plate-46 cell handles missing wells: a lookup by well name.

**Two versions (plan decision D3):** the subsets image 4 of the 9 fields of each well, so they count
about 4/9 of the cells. Numbers are shown as measured and scaled to a whole well (× 9/4).
"""),
        md(SERIES_MD),
        code(SETUP),
        md("## 1. The authors' table code, per series (files written next to each series' inputs)"),
        code(CELL_COUNTS_FN),
        code("""
all_df = {}
for series in SERIES_ORDER:
    profiles = tw.input_dict(series)
    out = tw.series_dir(series)
    # CellPaintMONO: check the authors' assumption that rows are in the same well order on every plate
    wells = {name: list(pd.read_csv(f, usecols=["Metadata_Well"]).Metadata_Well) for f, name in profiles.items()}
    print(label(series), "| same row order as the last plate:",
          {n: w == wells["ChromaLive + Hoechst"] for n, w in wells.items()})
    cell_count_df = cell_counts(profiles)
    cell_count_df.to_csv(out / 'cell_counts.csv', index=False)
    plate46_data = pd.read_csv(out / tw.fs_name('BR00122246'))
    plate46_data_df = plate46_data[['Metadata_Well', 'Metadata_Count_Cells']]
    plate46_data_df = plate46_data_df.rename(columns={'Metadata_Count_Cells': 'CP + MitoBrilliant'})
    plate46_data_df.to_csv(out / 'cell_counts_plate46.csv', index=False)
    cell_count_df = cell_count_df.drop(columns=['CP + MitoBrilliant'])
    all_df[series] = pd.merge(cell_count_df, plate46_data_df, on='Metadata_Well', how='outer')
    all_df[series].to_csv(out / 'cell_counts_all.csv', index=False)
    print("  wells:", len(all_df[series]), "| smallest / largest well per dye set:",
          {c: (int(all_df[series][c].min()), int(all_df[series][c].max())) for c in tw.DYE_ORDER})
"""),
        md("Check: Original (full) against the authors' published Supp Table 2 (`Supplemental_Table_2.csv`)."),
        code("""
published = pd.read_csv(tw.PUBLISHED / 'Supplemental_Table_2.csv')
print(published.columns.tolist())
pub = published.set_index("Metadata_Well")
mine = all_df["original_full"].set_index("Metadata_Well").reindex(pub.index)
print("largest difference, per dye set:", {c: float((mine[c] - pub[c]).abs().max()) for c in tw.DYE_ORDER if c in pub})
"""),
        md("""
## 2. Supp Table 2, three-way (the wells the subsets have)

One row per well: cells per well in each dye set for the three series, and the subsets scaled to a
whole well (× 9/4). Saved as `three_way/cell_counts_3way.csv`.
"""),
        code("""
counts = pd.concat([tw.well_counts(s) for s in SERIES_ORDER], ignore_index=True)
wide = counts.assign(series=counts.series.map(label)).pivot_table(
    index="Metadata_Well", columns=["dataset", "series"], values="cells")
subset_wells = sorted(set(counts.loc[counts.series == "original_subset", "Metadata_Well"]))
cols = []
for dye in tw.DYE_ORDER:
    cols.append((dye, "Original (full)"))
    for s in SERIES_ORDER[1:]:
        wide[(dye, label(s) + " × 9/4")] = (wide[(dye, label(s))] * 9 / 4).round(0)
        cols += [(dye, label(s)), (dye, label(s) + " × 9/4")]
table = wide.loc[subset_wells, cols]
table.to_csv(tw.THREE_WAY / "cell_counts_3way.csv")
table.head(12)
"""),
        md("""
## 3. Smallest, middle and largest well per dye set

As measured, the subsets scaled × 9/4, and Original (full) over the subsets' wells only (132;
BR00122246: 131).
"""),
        code("tw.count_summary(counts)"),
        md("## 4. Same well, subset against full"),
        code("""
fig = tw.count_scatter_figure(counts); fig.show()
full = counts[counts.series == "original_full"][["dataset", "Metadata_Well", "cells"]]
rows = []
for s in SERIES_ORDER[1:]:
    m = counts[counts.series == s].merge(full, on=["dataset", "Metadata_Well"], suffixes=("", "_full"))
    for dye, g in m.groupby("dataset"):
        rows.append({"dye set": dye, "series": label(s), "wells": len(g),
                     "Pearson r": round(float(np.corrcoef(g.cells, g.cells_full)[0, 1]), 3),
                     "median subset / full (4/9 = 0.444)": round(float((g.cells / g.cells_full).median()), 3)})
pd.DataFrame(rows).set_index(["dye set", "series"]).reindex(tw.DYE_ORDER, level=0)
"""),
        md("## 5. Plate heat maps (the authors' colour scale, cividis 0–5000): as measured, then scaled × 9/4"),
        code("""
for scaled in (False, True):
    tw.plate_heatmap_figure(counts, scaled=scaled).show()
"""),
        md(NOTES.get("counts", "")),
    ]


def siscpds_notebook():
    return [
        md("""
# cpg0029 — Distinctiveness with and without same-MoA compounds, three-way (Supp Fig 9)

The authors' `notebooks/PhenotypicDistinctiveness_siscpds_noteliminated_supplementary.ipynb`:
distinctiveness mAP computed twice with their `copairs_batches_newerversion`, unchanged:
`negdiffby_parameters=['Metadata_broad_sample', 'Metadata_MoA']` (compounds of the same MoA are not
used as negatives; the Fig 5 setting) and `['Metadata_broad_sample']` (they are). Run once per
series. Inputs: laid out by `PhenotypicActivity_3way.ipynb` (run it first). The first run writes
the same `_Distinctiveness` files as `PhenotypicDistinctiveness_3way.ipynb` (checked below).
"""),
        md(SERIES_MD),
        code(SETUP),
        code("""
import hashlib
def md5s(filename):
    return {p: hashlib.md5(open(p, 'rb').read()).hexdigest()
            for s in SERIES_ORDER for d in tw.result_dicts(s, filename) for p in d}
before = md5s('Distinctiveness')

mAP_treatment_dict, mAP_treatment_dict_in_sis = {}, {}
for series in SERIES_ORDER:
    dict_to_load_feature_selected = tw.input_dict(series)
    with no_show():
        mAP_treatment_plot, mAP_treatment_dict[series] = copairs_batches_newerversion(dict_to_load_feature_selected, negdiffby_parameters= ['Metadata_broad_sample', 'Metadata_MoA'], filename='Distinctiveness')
        mAP_treatment_plot_in_sis, mAP_treatment_dict_in_sis[series] = copairs_batches_newerversion(dict_to_load_feature_selected, negdiffby_parameters= ['Metadata_broad_sample'], filename='Distinctiveness_not_excluding_siscpds')
print("Fig 5 result files unchanged by the re-run:", before == md5s('Distinctiveness'))
excluding = pd.concat([tw.read_results(s, 'Distinctiveness') for s in SERIES_ORDER], ignore_index=True)
including = pd.concat([tw.read_results(s, 'Distinctiveness_not_excluding_siscpds') for s in SERIES_ORDER], ignore_index=True)
"""),
        md("## Supp Fig 9, three-way"),
        code("""
fig = tw.split_violin_figure(excluding, including, "Phenotypic distinctiveness, same-MoA compounds left out or kept as negatives (Supp Fig 9)")
fig.show()
"""),
        md("""
## Numbers: median mAP and % of compounds with corrected p < 0.05

First all compounds of each series (full: 90, subsets: 30), then Original (full) over the subsets'
30 compounds only (its p values from the run over all 90).
"""),
        code("""
display(tw.with_without_table(excluding, including))
print("Same compounds in all series:")
display(tw.with_without_table(excluding, including, same_compounds=True))
"""),
        md("## % retrieved (p < 0.05) with the authors' seed (2) and the range over seeds 0–9"),
        code("""
for name, filename, res in [("excluding same-MoA", 'Distinctiveness', excluding),
                            ("including same-MoA", 'Distinctiveness_not_excluding_siscpds', including)]:
    spread = pd.concat([tw.seed_spread(s, filename) for s in SERIES_ORDER], ignore_index=True)
    print(name); display(tw.retrieved_table(spread, res))
"""),
        md(NOTES.get("supp9", "")),
    ]


NEW_NOTEBOOKS = {
    "ComparisonOfDyeSets_3way.ipynb": comparison_notebook,
    "ComparisonOfDyeSets_supplementary_3way.ipynb": comparison_supp_notebook,
    "mAP_of_individual_compounds_3way.ipynb": lambda: moa_notebook("PhenotypicActivity"),
    "mAP_of_individual_compounds_PhenotypicDistinctiveness_3way.ipynb": lambda: moa_notebook("Distinctiveness"),
    "FractionRetreived_3way.ipynb": fraction_notebook,
    "Cellcounts_supplementary_3way.ipynb": cellcounts_notebook,
    "PhenotypicDistinctiveness_siscpds_noteliminated_supplementary_3way.ipynb": siscpds_notebook,
}


# ================================================================== published feature list (main notebooks)
# Decision 2026-12-14: main notebooks use the published feature list; *_own_features are kept as run.

OWN_FEATURES = {
    "PhenotypicActivity_3way_own_features.ipynb": activity_notebook,
    "PhenotypicDistinctiveness_3way_own_features.ipynb": distinctiveness_notebook,
    **{name.replace("_3way.ipynb", "_3way_own_features.ipynb"): fn for name, fn in NEW_NOTEBOOKS.items()},
}

SERIES_MD_PUBLISHED = '''
**Series** (colours from the 2026_10_27 figure style):

| Series | Profiles |
|---|---|
| Original (full), green | the published profiles: Gallery `_normalized_feature_select_negcon_batch` (BR00122249: the authors' `_wo_phasefeatures` file); 90 compounds + 24 DMSO wells, 9 fields per well |
| Original (subset), orange | our PROFILING step on the raw images of the subset (30 compounds, all 4 wells, + 12 DMSO wells, 4 of 9 fields per well), normalised to DMSO (`_normalized_negcon`), then cut to **the published feature list** of the same plate |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields |

**Published feature list (decision 2026-12-14).** The subsets do not run a feature selection of
their own: each subset keeps exactly the features of the published feature-selected profile of the
same plate (676 / 676 / 703 / 590 features; BR00122249: the 1,638 features of the authors'
phase-rule file). No values are changed. A published feature that a subset does not measure, or
that is blank or infinite in any of its wells, is left out for that series only; the list is in
`three_way/<series>/published_features/published_features_dropped.csv`. The authors do nothing
else between feature selection and copairs; BR00122249 is saved with its row index, as the authors
saved their phase-rule file (their copairs function then reads that index column as one more
feature, in all three series alike). The version where each subset runs the authors' feature
selection on its own data is in the `*_3way_own_features.ipynb` notebooks.
'''

PUBLISHED_INPUTS = '''
## 1. Inputs: the subsets on the published feature list

Original (full): the published files (laid out by the own-features notebook; copied again here if
missing). Subsets: their `_normalized_negcon` profiles cut to the published feature list.
'''

PUBLISHED_INPUTS_CODE = """
if not all((tw.series_dir("original_full") / tw.fs_name(p)).exists() for p in tw.PLATES):
    for p in tw.PLATES:
        tw.copy_plain(tw.FULL_INPUTS / tw.fs_name(p), tw.series_dir("original_full") / tw.fs_name(p))
summary, dropped = tw.prepare_published_inputs()
summary
"""

PUBLISHED_CHECK = '''
## 2. Feature-list check

How many published features each subset could use, and which ones were left out and why
("blank" = no value in some wells, "infinite" = an infinite value after normalisation, "not
measured" = our CellProfiler does not compute it). The comparison of each subset's own feature
selection with the published one is in `PhenotypicActivity_3way_own_features.ipynb`.
'''

PUBLISHED_CHECK_CODE = """
display(summary.pivot(index="dye set", columns="series", values="left out").reindex(tw.DYE_ORDER))
if len(dropped):
    print("Left out, by reason (number of plate x feature pairs):")
    display(dropped.groupby(["series", "reason"]).size().unstack(fill_value=0))
    display(dropped.sort_values(["series", "plate", "feature"]).reset_index(drop=True))
"""

COMPARE_MD = '''
## Published feature list against each subset's own feature selection

Same numbers from the `*_3way_own_features` run (each subset's own feature selection), next to this
run (published feature list) and Original (full). {what}
'''

COMPARE_CODE = {
    "activity": ("Median mAP and % of compounds with corrected p < 0.05 (seed 2), phenotypic activity.",
                 "tw.own_vs_published('PhenotypicActivity')"),
    "distinctiveness": ("Median mAP and % of compounds with corrected p < 0.05 (seed 2), phenotypic distinctiveness.",
                        "tw.own_vs_published('Distinctiveness')"),
    "comparison": ("r² of the trend line.", """
rows = []
for metric, fn in [("Activity", "PhenotypicActivity"), ("Distinctiveness", "Distinctiveness")]:
    own = {s: cell_count_norm_colorscheme(*tw.result_dicts(s, fn, 'own_features'))[1] for s in SERIES_ORDER}
    r_own = tw.r2_table(own, pairs_by_metric[metric], scatter_plot_comparison_colorblack_trendline)
    t = pd.DataFrame({"Original (full)": r2[metric]["Original (full)"],
                      "Original (full), same 30": r2[metric]["Original (full), same 30 compounds"]})
    for s in SERIES_ORDER[1:]:
        t[f"{label(s)}, own features"] = r_own[label(s)]
        t[f"{label(s)}, published list"] = r2[metric][label(s)]
    rows.append(t.set_index(metric + ": " + t.index))
pd.concat(rows)
"""),
    "moa": ("Per compound, how far each subset is from Original (full): median absolute mAP difference over the 30 compounds, and the number off by 0.3 or more.", """
own_frames = {s: cell_count_norm_colorscheme(*tw.result_dicts(s, FILENAME, 'own_features'))[1] for s in SERIES_ORDER}
own_tab, pub_tab = tw.moa_agreement(tw.moa_long(own_frames)), tw.moa_agreement(long)
cols = [c for c in pub_tab.columns if c.startswith("Original (full) vs")]
pd.concat({"own features": own_tab[cols], "published list": pub_tab[cols]}, axis=1)
"""),
    "fraction": ("% of each series' own compounds (90 or 30) with corrected p < 0.05 (seed 2), and median mAP.", """
display(tw.own_vs_published('wrt_Control_woNAN', n_by_series=True))
display(tw.own_vs_published('Distinctiveness', n_by_series=True))
"""),
    "counts": ("Cell counts do not depend on the features: check that both variants carry the same counts.", """
for s in SERIES_ORDER[1:]:
    a, b = tw.well_counts(s, 'own_features'), tw.well_counts(s, 'published_features')
    m = a.merge(b, on=["dataset", "Metadata_Well"], suffixes=("_own", "_published"))
    print(label(s), "| wells:", len(a), len(b), "| largest difference in cells per well:",
          float((m.cells_own - m.cells_published).abs().max()))
"""),
    "siscpds": ("Median mAP and % p < 0.05, same-MoA compounds left out (first table) and kept (second).", """
display(tw.own_vs_published('Distinctiveness'))
display(tw.own_vs_published('Distinctiveness_not_excluding_siscpds'))
"""),
}

NOTES_PUBLISHED = {
    "fig4": """
## In plain words (Fig 4, published feature list)

Activity = can a compound's wells be told apart from the DMSO wells (mAP 1 = always). Median mAP
over the same 30 compounds (Original (full) over its 30 matching compounds); the DMSO group row is
not counted (numbers updated 2026-12-16, `docs/downstream_deviations.md` D-29-1, D-29-2):

| Dye set | Original (full) | Original (subset) | MicroSplit (subset) | (own features: subset / MicroSplit) |
|---|---|---|---|---|
| Standard CP | 1.00 | 1.00 | 1.00 | 1.00 / 0.97 |
| CP + MitoBrilliant | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| CP + Phalloidin 400LS | 1.00 | 1.00 | 0.98 | 1.00 / 0.95 |
| Standard CP after ChromaLive | 0.88 | 0.99 | 0.71 | 0.97 / 0.73 |
| ChromaLive + Hoechst | 0.58 | 0.57 | 0.51 | 0.56 / 0.52 |

- Both subsets use one feature list: a published feature is left out of both if either subset has
  it blank or infinite in some well (5–19 per plate; mostly image-quality and correlation features
  that do not vary over the 12 DMSO wells).
- Results hardly change against each subset's own feature selection; the main difference stays:
  MicroSplit lowers activity on Standard CP after ChromaLive (0.71 against 0.99; 47 % of compounds
  with p < 0.05 against 70 %).
- **Found while doing this (the authors' method, kept unchanged):** the BR00122249 file
  (ChromaLive + Hoechst) was saved with its row number as an extra column, and the authors' copairs
  function uses every non-metadata column as a feature, so the row number (0–383) is part of the
  profile. See the correction section below.
""",
    "fig5": """
## In plain words (Fig 5, published feature list)

Distinctiveness = can a compound be told apart from the other compounds (same-MoA compounds not
counted). Median mAP; Original (full) also over the subsets' 30 compounds:

| Dye set | Original (full), 90 / same 30 | Original (subset) | MicroSplit (subset) | (own features: subset / MicroSplit) |
|---|---|---|---|---|
| Standard CP | 0.36 / 0.51 | 0.61 | 0.55 | 0.63 / 0.51 |
| CP + MitoBrilliant | 0.37 / 0.46 | 0.63 | 0.59 | 0.67 / 0.65 |
| CP + Phalloidin 400LS | 0.46 / 0.50 | 0.62 | 0.52 | 0.64 / 0.36 |
| Standard CP after ChromaLive | 0.32 / 0.47 | 0.55 | 0.28 | 0.45 / 0.29 |
| ChromaLive + Hoechst | 0.26 / 0.24 | 0.25 | 0.25 | 0.24 / 0.25 |

- The subsets score higher than the full data because each compound is compared with 29 others
  instead of 89.
- With the published list, MicroSplit on Phalloidin 400LS comes much closer to the raw subset images
  (0.52 against 0.62; own features 0.36 against 0.64). On Standard CP after ChromaLive MicroSplit
  stays far lower (0.28 against 0.55), and only 37 % of its compounds reach p < 0.05 (raw subset 67 %).
""",
    "fig8": """
## In plain words (Fig 8, published feature list)

Each dot is one compound: its mAP with Standard CP (across) against Standard CP on cells first imaged
live with ChromaLive (up). r² = how well one straight line explains the dots (1 = perfectly).

| r² | Original (full), 90 | Original (full), same 30 | Original (subset) | MicroSplit (subset) | (own features: subset / MicroSplit) |
|---|---|---|---|---|---|
| Activity (8A) | 0.835 (paper 0.835) | 0.809 | 0.561 | 0.515 | 0.643 / 0.485 |
| Distinctiveness (8B) | 0.560 (paper 0.559) | 0.481 | 0.597 | 0.256 | 0.695 / 0.396 |

- On the raw subset images the two protocols agree about as well as in the full data for
  distinctiveness and less for activity. On the MicroSplit predictions they agree less,
  above all for distinctiveness (0.26): 11 of 30 compounds differ by 0.3 or more (raw subset 4 of 30,
  full data 20 of 90).
- mAP and r² do not depend on a random seed; with 30 dots one or two compounds move r² a lot.
""",
    "supp7": """
## In plain words (Supp Fig 7, published feature list)

| r² (Standard CP against ...) | Original (full) | Original (full), same 30 | Original (subset) | MicroSplit (subset) | (own features: subset / MicroSplit) |
|---|---|---|---|---|---|
| Activity: CP + MitoBrilliant | 0.856 | 0.808 | 0.655 | 0.642 | 0.672 / 0.588 |
| Activity: CP + Phalloidin 400LS | 0.822 | 0.883 | 0.598 | 0.779 | 0.579 / 0.762 |
| Activity: ChromaLive + Hoechst | 0.423 (paper 0.422) | 0.479 | 0.349 | 0.389 | 0.377 / 0.427 |
| Distinctiveness: CP + MitoBrilliant | 0.727 | 0.828 | 0.772 | 0.676 | 0.877 / 0.736 |
| Distinctiveness: CP + Phalloidin 400LS | 0.727 | 0.680 | 0.743 | 0.536 | 0.793 / 0.541 |
| Distinctiveness: ChromaLive + Hoechst | 0.302 (paper 0.302) | 0.312 | 0.182 | 0.353 | 0.281 / 0.585 |

- The paper's message, "MitoBrilliant and Phalloidin 400LS give nearly the same answers as Standard
  CP, ChromaLive + Hoechst clearly different ones", holds in Original (subset) for both measures and,
  on the published list, also in MicroSplit (subset) (activity 0.64 and 0.78 against 0.39;
  distinctiveness 0.68 and 0.54 against 0.35). With each subset's own features MicroSplit had
  ChromaLive + Hoechst above Phalloidin for distinctiveness (0.585 against 0.541).
""",
    "moa_activity": """
## In plain words (Supp Fig 2, published feature list)

Each panel is one drug mechanism (MoA); dots are its compounds' activity mAP in the five dye sets.
Most compounds sit at or near 1 in every series.

- Median difference per compound from Original (full), dye sets in figure order: Original (subset)
  0.00, 0.00, 0.00, 0.04, 0.09; MicroSplit (subset) 0.00, 0.00, 0.01, 0.06, 0.08.
- Compounds off by 0.3 or more (of 30): Original (subset) 2, 0, 5, 1, 0; MicroSplit (subset) 1, 3, 3,
  3, 0; MicroSplit against the raw subset images 0, 0, 0, 2, 0.
- Own features gave nearly the same picture (MicroSplit off by 0.3 or more: 1, 4, 2, 4, 0).
""",
    "moa_distinctiveness": """
## In plain words (Supp Fig 4, published feature list)

Same layout for distinctiveness; these values move more, partly because the subsets compare each
compound with 29 others instead of 89.

- Median difference per compound from Original (full): Original (subset) 0.06–0.12, MicroSplit
  (subset) 0.09–0.10.
- Compounds off by 0.3 or more (of 30), figure order: Original (subset) vs full 1, 2, 0, 2, 4;
  MicroSplit vs full 3, 5, 3, 5, 2; MicroSplit vs Original (subset) 0, 1, 5, 9, 3.
- So the raw subset images stay close to the full data on the published list (own features: 6, 5, 3,
  2, 4 off by 0.3); MicroSplit differs most on Phalloidin 400LS and Standard CP after ChromaLive.
""",
    "supp3": """
## In plain words (Supp Fig 3, published feature list)

Percent of each series' own compounds (90 or 30) with corrected p below 0.05 (seed 2; DMSO group row
not counted, D-29-1). Own-features values in brackets. The dashed black line in the figure is the
authors' function on their published files (D-29-3).

| p < 0.05 | Standard CP | CP + MitoBrilliant | CP + Phalloidin 400LS | Std CP after ChromaLive | ChromaLive + Hoechst |
|---|---|---|---|---|---|
| Activity: Original (full) | 66.7 | 67.8 | 63.3 | 65.6 | 63.3 |
| Activity: Original (full), same 30 | 66.7 | 70.0 | 63.3 | 70.0 | 53.3 |
| Activity: Original (subset) | 70.0 (70.0) | 70.0 (63.3) | 73.3 (70.0) | 70.0 (66.7) | 36.7 (36.7) |
| Activity: MicroSplit (subset) | 70.0 (66.7) | 66.7 (66.7) | 66.7 (66.7) | 46.7 (43.3) | 43.3 (43.3) |
| Distinctiveness: Original (full) | 73.3 | 70.0 | 72.2 | 68.9 | 78.9 |
| Distinctiveness: Original (full), same 30 | 83.3 | 66.7 | 66.7 | 73.3 | 63.3 |
| Distinctiveness: Original (subset) | 83.3 (80.0) | 66.7 (66.7) | 76.7 (76.7) | 66.7 (66.7) | 40.0 (36.7) |
| Distinctiveness: MicroSplit (subset) | 66.7 (70.0) | 66.7 (66.7) | 70.0 (66.7) | 36.7 (60.0) | 40.0 (40.0) |

- ChromaLive + Hoechst drops to 37–43 % in both subsets (full data 53–79 %): a subset effect (12 DMSO
  wells, 4 of 9 fields), not MicroSplit. On Standard CP after ChromaLive MicroSplit alone drops
  (activity 47 % against 70 %; distinctiveness 37 % against 67 %; at p < 0.001 activity 17 % against 50 %).
- The seed bands in the figure show how much each number moves over seeds 0–9; the strictest
  threshold moves most.
- With the authors' function unchanged (÷ 90) the subsets show a third of these values; that is the
  fixed 90 in their code. Our Original (full) activity line differs from the published one by up to
  4.5 points (published `_wrt_Control_woNAN` p values cannot be remade exactly, REPRODUCTION_CHECK.md 3.2).
""",
    "counts": """
## In plain words (Supp Table 2)

Cells counted in each well; the subsets image 4 of 9 fields, so they should count 4/9 = 0.444 of the
full data. Cell counts do not depend on the feature list (checked above: identical in both variants).

- Original (full) equals the published Supp Table 2 exactly (384 wells, difference 0).
- Same well, subset against full: Pearson r 0.993–0.997; median ratio 0.441–0.445 for Original
  (subset), 0.433–0.438 for MicroSplit (subset): about 1–2 % fewer cells found on the MicroSplit
  predictions, most in nearly empty wells (smallest MitoBrilliant well 17 vs 9 cells; × 9/4: 38 vs 20;
  full 42).
""",
    "supp9": """
## In plain words (Supp Fig 9, published feature list)

Distinctiveness with compounds of the same mechanism left out (the Fig 5 setting, lower halves) or
kept as negatives (upper halves). Median mAP, left out / kept:

| | Standard CP | CP + MitoBrilliant | CP + Phalloidin 400LS | Std CP after ChromaLive | ChromaLive + Hoechst |
|---|---|---|---|---|---|
| Original (full) | 0.36 / 0.36 | 0.37 / 0.37 | 0.46 / 0.37 | 0.32 / 0.32 | 0.26 / 0.26 |
| Original (full), same 30 | 0.51 / 0.46 | 0.46 / 0.46 | 0.50 / 0.50 | 0.47 / 0.46 | 0.24 / 0.24 |
| Original (subset) | 0.61 / 0.61 | 0.63 / 0.63 | 0.62 / 0.62 | 0.55 / 0.55 | 0.25 / 0.25 |
| MicroSplit (subset) | 0.55 / 0.55 | 0.59 / 0.59 | 0.52 / 0.52 | 0.28 / 0.28 | 0.25 / 0.24 |

- As in the paper, keeping same-MoA compounds changes little. In the subsets it changes almost
  nothing: only 4 of their 26 MoAs have two compounds, so only 8 compounds can change.
- Against own features: Original (subset) 0.61–0.63 instead of 0.63–0.67 on the Standard CP-type
  plates; MicroSplit on Phalloidin 400LS 0.52 instead of 0.36.
""",
}


def published(name, cells, kind, note_keys=()):
    """The own-features cell list of a notebook, switched to the published feature list."""
    own_name = name.replace("_3way.ipynb", "_3way_own_features.ipynb")
    out = []
    for i, cell in enumerate(cells):
        src = cell["source"]
        if i == 0:
            out.append(md(src + f"""

**Main version: both subsets on the published feature list** (decision 2026-12-14). The same
notebook with each subset's own feature selection: `{own_name}`."""))
        elif cell["cell_type"] == "markdown" and src == SERIES_MD.strip("\n"):
            out.append(md(SERIES_MD_PUBLISHED))
        elif cell["cell_type"] == "code" and src == SETUP.strip("\n"):
            out.append(code(SETUP + '\n# CellPaintMONO: subsets on the published feature list (decision 2026-12-14)\ntw.set_variant("published_features")\n'))
        elif src.startswith("## 1. Inputs\n"):
            out.append(md(PUBLISHED_INPUTS))
        elif "tw.prepare_inputs(" in src:
            out.append(code(PUBLISHED_INPUTS_CODE))
        elif src.startswith("## 2. Feature-selection check"):
            out += [md(PUBLISHED_CHECK), code(PUBLISHED_CHECK_CODE)]
        elif ("phase_rule_dropped" in src or src.startswith("### Features that differ")
              or "for dye, result in details.items()" in src or "do not measure, by channel" in src):
            continue  # the own-features comparison; replaced by the feature-list check
        elif cell["cell_type"] == "markdown" and any(src == NOTES.get(k, "").strip("\n") for k in note_keys):
            continue  # own-features numbers; the published-list summary is added below
        else:
            src = src.replace('"cell_counts_3way.csv"', '"cell_counts_3way_published_features.csv"')
            src = src.replace("`three_way/cell_counts_3way.csv`", "`three_way/cell_counts_3way_published_features.csv`")
            out.append(dict(cell, source=src))
    what, comp = COMPARE_CODE[kind]
    out += [md(COMPARE_MD.format(what=what)), code(comp)]
    for k in note_keys or (kind,):
        if NOTES_PUBLISHED.get(k):
            out.append(md(NOTES_PUBLISHED[k]))
    return out


def moa_published(metric):
    cells = moa_notebook(metric)
    filename = "PhenotypicActivity" if metric == "PhenotypicActivity" else "Distinctiveness"
    key = "moa_activity" if metric == "PhenotypicActivity" else "moa_distinctiveness"
    name = ("mAP_of_individual_compounds_3way.ipynb" if metric == "PhenotypicActivity"
            else "mAP_of_individual_compounds_PhenotypicDistinctiveness_3way.ipynb")
    out = published(name, cells, "moa", (key,))
    for c in out:
        if c["cell_type"] == "code":
            c["source"] = c["source"].replace("FILENAME", repr(filename))
    return out


CORRECTION_MD = """
## Correction: BR00122249 row-number column

**Everything above keeps the authors' version** (decision 2026-12-14). This section is an extra,
clearly separate result.

The authors saved their BR00122249 file (ChromaLive + Hoechst, after the phase rule) together with
its row number, so the file has an extra column `Unnamed: 0` holding 0, 1, 2, … for the wells.
Their copairs function treats every column without "Metadata" in its name as a feature, so the row
number becomes one of the features. The other four plates do not have this column.

Here copairs activity is run once more for ChromaLive + Hoechst only, on a copy of each series' file
without that column: Original (full) from the published file, both subsets from their
published-list file. Nothing else changes (same function, same settings, seed 2). The results go
to `three_way/<series>/corrected_BR00122249/`; no existing file is overwritten.
"""

CORRECTION_CODE = [
    """
corrected_inputs = tw.prepare_corrected_BR00122249()
corrected_inputs
""",
    """
for series in SERIES_ORDER:
    with no_show():
        copairs_batches_newerversion(tw.corrected_input_dict(series),
                                     negdiffby_parameters=['Metadata_control_type'], filename='PhenotypicActivity')
tw.corrected_table('PhenotypicActivity')
""",
    """
cl = tw.DYE_ORDER[-1]
authors_cl = results[results.dataset == cl].assign(dataset=f"{cl}, authors' version")
corrected_cl = pd.concat([tw.read_corrected(s) for s in SERIES_ORDER], ignore_index=True)
corrected_cl = corrected_cl.assign(dataset=f"{cl}, corrected")
rows = [f"{cl}, authors' version", f"{cl}, corrected"]
fig_corr = tw.violin_figure(pd.concat([authors_cl, corrected_cl], ignore_index=True),
                            "Phenotypic activity, ChromaLive + Hoechst (Fig 4A panel)", categories=rows, height_mm=70)
fig_corr.update_layout(width=ns.mm(180), height=ns.mm(70)); fig_corr.show()
""",
]

CORRECTION_NOTE = """
### In plain words (correction)

The row number is not a measurement: it only says where a well sits in the file. The authors'
copairs treats it as one more feature, so every profile carries a number that has nothing to do
with the cells. Without it, ChromaLive + Hoechst looks clearly more active in all three series
(median mAP; % of the compounds, 90 or 30, with corrected p < 0.05; DMSO group row not counted):

| Series | Authors' version | Corrected |
|---|---|---|
| Original (full), 90 compounds | 0.67, 63.3 % (57 of 90) | 0.99, 73.3 % (66 of 90) |
| Original (full), same 30 compounds | 0.58, 53.3 % (16 of 30) | 0.76, 63.3 % (19 of 30) |
| Original (subset) | 0.57, 36.7 % (11 of 30) | 0.66, 46.7 % (14 of 30) |
| MicroSplit (subset) | 0.51, 43.3 % (13 of 30) | 0.66, 46.7 % (14 of 30) |

- Part of the paper's low ChromaLive + Hoechst activity (Fig 4A) comes from this column, not
  from the dyes.
- The subsets still trail Original (full) over the same 30 compounds (0.66 and 0.66 against
  0.76), and MicroSplit matches Original (subset). So the three-way conclusions above
  do not change.
- Only activity on BR00122249 was rerun. Distinctiveness (Fig 5) and the figures built on it keep
  the authors' version.
"""


def with_correction(cells):
    cells = cells + [md(CORRECTION_MD)] + [code(c) for c in CORRECTION_CODE]
    if CORRECTION_NOTE.strip():
        cells.append(md(CORRECTION_NOTE))
    return cells


NO_IQ_MD = """
## Extra: without the image-quality features

**Everything above keeps the authors' features** (decision 2026-12-16, deviation D-29-4 in
`docs/downstream_deviations.md`). This section is an extra, clearly separate result.

The profiles include 'image quality' features (`Image_ImageQuality_*`: focus scores, the share of
pixels at the image's maximum value, and similar). They describe the photograph, not the cells. With
only 12 DMSO wells per subset plate, some of them have almost no spread among the DMSO wells, so
after normalisation a few wells get values in the thousands and dominate their profile. The clearest
case is `Image_ImageQuality_PercentMaximal_OrigDNA` on BR00122248 (Standard CP after ChromaLive) in
MicroSplit (subset), where values reach 7,000–9,600 against about 60 in Original (subset).

Here {what} is run once more for every series and dye set on the same inputs without the
`Image_ImageQuality_*` columns (same function, same settings, seed 2). Results go to
`three_way/<series>/published_features_no_image_quality/`; no existing file is overwritten.
"""

NO_IQ_CODE = {
    "activity": ("copairs activity", """
no_iq_inputs = tw.prepare_no_image_quality_inputs()
display(no_iq_inputs.pivot(index="dye set", columns="series", values="image-quality features removed").reindex(tw.DYE_ORDER))
for series in SERIES_ORDER:
    with no_show():
        copairs_batches_newerversion(tw.input_dict(series, tw.NO_IQ),
                                     negdiffby_parameters=['Metadata_control_type'], filename='PhenotypicActivity')
tw.no_image_quality_table('PhenotypicActivity')
"""),
    "distinctiveness": ("copairs distinctiveness", """
no_iq_inputs = tw.prepare_no_image_quality_inputs()
for series in SERIES_ORDER:
    with no_show():
        copairs_batches_newerversion(tw.input_dict(series, tw.NO_IQ),
                                     negdiffby_parameters=['Metadata_broad_sample', 'Metadata_MoA'], filename='Distinctiveness')
tw.no_image_quality_table('Distinctiveness')
"""),
}

NO_IQ_NOTES = {
    "activity": """
### In plain words (without image-quality features)

% of compounds with corrected p < 0.05 (seed 2), with / without the `Image_ImageQuality_*` features:

| Dye set | Original (full) | Original (subset) | MicroSplit (subset) |
|---|---|---|---|
| Standard CP | 66.7 / 67.8 | 70.0 / 70.0 | 70.0 / 70.0 |
| CP + MitoBrilliant | 67.8 / 70.0 | 70.0 / 70.0 | 66.7 / 70.0 |
| CP + Phalloidin 400LS | 63.3 / 70.0 | 73.3 / 73.3 | 66.7 / 66.7 |
| Standard CP after ChromaLive | 65.6 / 66.7 | 70.0 / 70.0 | **46.7 / 66.7** |
| ChromaLive + Hoechst | 63.3 / 63.3 | 36.7 / 43.3 | 43.3 / 43.3 |

- Without them, MicroSplit on Standard CP after ChromaLive (plate BR00122248) catches up with the raw
  subset images (67 % against 70 %; median mAP 0.98 against 1.00). Its gap in the main result comes
  almost entirely from image-quality features (above all `PercentMaximal_OrigDNA`), which vary almost
  not at all over the 12 DMSO wells of the MicroSplit plate, so a few wells get values of 7,000–9,600.
- The other dye sets barely move. ChromaLive + Hoechst stays low in both subsets: that is the subset,
  not the image-quality features.
- Original (full) also rises a little (Phalloidin 400LS median 0.87 → 1.00).
""",
    "distinctiveness": """
### In plain words (without image-quality features)

% of compounds with corrected p < 0.05 (seed 2), with / without the image-quality features:

| Dye set | Original (full) | Original (subset) | MicroSplit (subset) |
|---|---|---|---|
| Standard CP | 73.3 / 71.1 | 83.3 / 83.3 | 66.7 / 66.7 |
| CP + MitoBrilliant | 70.0 / 71.1 | 66.7 / 66.7 | 66.7 / 70.0 |
| CP + Phalloidin 400LS | 72.2 / 73.3 | 76.7 / 73.3 | 70.0 / 70.0 |
| Standard CP after ChromaLive | 68.9 / 71.1 | 66.7 / 66.7 | **36.7 / 66.7** |
| ChromaLive + Hoechst | 78.9 / 80.0 | 40.0 / 56.7 | 40.0 / 43.3 |

- Same picture: without them MicroSplit on Standard CP after ChromaLive matches the raw subset images
  (67 % both; median mAP 0.58 against 0.70, before 0.28 against 0.55).
- Median mAP rises in every series without them (e.g. Original (full) Standard CP 0.36 → 0.52):
  the image-quality features add noise to distinctiveness everywhere.
""",
}


def with_no_image_quality(cells, kind):
    what, code_ = NO_IQ_CODE[kind]
    cells = cells + [md(NO_IQ_MD.format(what=what)), code(code_)]
    if NO_IQ_NOTES.get(kind, "").strip():
        cells.append(md(NO_IQ_NOTES[kind]))
    return cells


PUBLISHED_NOTEBOOKS = {
    "PhenotypicActivity_3way.ipynb": lambda: with_no_image_quality(with_correction(published("PhenotypicActivity_3way.ipynb", activity_notebook(), "activity", ("fig4",))), "activity"),
    "PhenotypicDistinctiveness_3way.ipynb": lambda: with_no_image_quality(published("PhenotypicDistinctiveness_3way.ipynb", distinctiveness_notebook(), "distinctiveness", ("fig5",)), "distinctiveness"),
    "ComparisonOfDyeSets_3way.ipynb": lambda: published("ComparisonOfDyeSets_3way.ipynb", comparison_notebook(), "comparison", ("fig8",)),
    "ComparisonOfDyeSets_supplementary_3way.ipynb": lambda: published("ComparisonOfDyeSets_supplementary_3way.ipynb", comparison_supp_notebook(), "comparison", ("supp7",)),
    "mAP_of_individual_compounds_3way.ipynb": lambda: moa_published("PhenotypicActivity"),
    "mAP_of_individual_compounds_PhenotypicDistinctiveness_3way.ipynb": lambda: moa_published("Distinctiveness"),
    "FractionRetreived_3way.ipynb": lambda: published("FractionRetreived_3way.ipynb", fraction_notebook(), "fraction", ("supp3",)),
    "Cellcounts_supplementary_3way.ipynb": lambda: published("Cellcounts_supplementary_3way.ipynb", cellcounts_notebook(), "counts", ("counts",)),
    "PhenotypicDistinctiveness_siscpds_noteliminated_supplementary_3way.ipynb": lambda: published("PhenotypicDistinctiveness_siscpds_noteliminated_supplementary_3way.ipynb", siscpds_notebook(), "siscpds", ("supp9",)),
}


KEY_SETUP = '''
import pandas as pd
import plotly.io as pio
import three_way_cpg0029 as tw
from cellpaintmono.plotting.three_way import SERIES_ORDER, label
from cellpaintmono.plotting import figure_style as ns

pio.renderers.default = "notebook_connected"
tw.set_variant("published_features")
moa = pd.read_csv(tw.MOA_FILE)
results = {f: pd.concat([tw.read_results(s, f) for s in SERIES_ORDER], ignore_index=True)
           for f in ["PhenotypicActivity", "Distinctiveness"]}


def only(fig, series):
    """Keep the traces of the chosen series."""
    names = {label(s) for s in series}
    fig.data = tuple(t for t in fig.data if t.name in names)
    return fig
'''


def violin_cell(fn, title):
    return f'''
WIDTH_MM, HEIGHT_MM = 180, 110
X_RANGE = [0, 1.02]
MARKER_SIZE = 1.6
SERIES = SERIES_ORDER  # e.g. ["original_full", "microsplit_predicted_subset"]
SAME_30 = False  # True: Original (full) only over the subsets' 30 compounds

d = results["{fn}"]
if SAME_30:
    d = d[(d.series != "original_full") | d.Metadata_broad_sample.isin(tw.subset_compounds())]
fig = only(tw.violin_figure(d, "{title}", height_mm=HEIGHT_MM), SERIES)
fig.update_traces(marker_size=MARKER_SIZE)
fig.update_xaxes(range=X_RANGE)
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM)); fig.show()
'''


def per_compound_cell(fn, title):
    return f'''
WIDTH_MM, HEIGHT_MM = 180, 225
Y_RANGE = [-0.05, 1.05]
MAX_MARKER_PX = 7  # marker diameter of the largest cell count
TOP_MARGIN_MM = 18  # room for the two-line title
TITLE_TOP_MM = 3  # gap between the figure top and the title
SERIES = SERIES_ORDER
SCALED = True  # True: subsets' cell counts × 9/4 (4 of 9 fields imaged)

counts = pd.concat([tw.cell_counts(s, scaled=SCALED) for s in SERIES_ORDER], ignore_index=True)
note = "Marker area: mean cells per well" + (", subsets scaled × 9/4" if SCALED else ", as measured")
fig = only(tw.per_compound_figure(results["{fn}"], counts, moa, "{title}", note), SERIES)
fig.update_traces(marker_sizeref=2.0 * counts["cells"].max() / MAX_MARKER_PX ** 2)
fig.update_yaxes(range=Y_RANGE)
fig.update_layout(margin_t=ns.mm(TOP_MARGIN_MM), title=dict(yref="container", y=1 - TITLE_TOP_MM / HEIGHT_MM, yanchor="top"))
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM)); fig.show()
'''


def key_figures_notebook():
    return [
        md('''
# cpg0029 — key figures, three-way

Fig 4 and Fig 5 of Sivagurunathan et al. 2025 for the three series: Original (full), Original
(subset), MicroSplit (subset). Both subsets use the published feature list. This notebook only
reads saved results; each section names the notebook that computes them.
'''),
        code(KEY_SETUP),
        md('''
## Fig 4A — phenotypic activity by dye set

Data: `PhenotypicActivity_3way.ipynb`. Median mAP over the same 30 compounds is 1.00 in all
series on the three Standard CP-type plates. On Standard CP after ChromaLive, MicroSplit drops to
0.71 (Original (subset) 0.99, Original (full) 0.88).
'''),
        code(violin_cell("PhenotypicActivity", "Phenotypic activity (Fig 4A)")),
        md('''
## Fig 4B — phenotypic activity per compound, by MoA

Data: `PhenotypicActivity_3way.ipynb`. Only the subsets' 30 compounds; marker area is the mean
number of cells per well.
'''),
        code(per_compound_cell("PhenotypicActivity", "Phenotypic activity per compound (Fig 4B)")),
        md('''
## Fig 5A — phenotypic distinctiveness by dye set

Data: `PhenotypicDistinctiveness_3way.ipynb`. Median mAP over the same 30 compounds: Original
(full) 0.24–0.51, Original (subset) 0.25–0.63, MicroSplit (subset) 0.25–0.59. MicroSplit is lowest
on Standard CP after ChromaLive (0.28 against 0.55 and 0.47).
'''),
        code(violin_cell("Distinctiveness", "Phenotypic distinctiveness (Fig 5A)")),
        md('''
## Fig 5B — phenotypic distinctiveness per compound, by MoA

Data: `PhenotypicDistinctiveness_3way.ipynb`.
'''),
        code(per_compound_cell("Distinctiveness", "Phenotypic distinctiveness per compound (Fig 5B)")),
        md('''
## Corrected ChromaLive + Hoechst panel (Fig 4A)

Data: `PhenotypicActivity_3way.ipynb`, section "Correction: BR00122249 row-number column". The
authors' BR00122249 file carries its row number as a feature. Without it the median activity is
0.99 instead of 0.67 in Original (full), 0.66 instead of 0.57 in Original (subset), and 0.66
instead of 0.51 in MicroSplit (subset).
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 70
X_RANGE = [0, 1.02]
MARKER_SIZE = 1.6
SERIES = SERIES_ORDER

cl = tw.DYE_ORDER[-1]
rows = [f"{cl}, authors' version", f"{cl}, corrected"]
a = results["PhenotypicActivity"].query("dataset == @cl").assign(dataset=rows[0])
c = pd.concat([tw.read_corrected(s) for s in SERIES_ORDER], ignore_index=True).assign(dataset=rows[1])
fig = only(tw.violin_figure(pd.concat([a, c], ignore_index=True),
                            "Phenotypic activity, ChromaLive + Hoechst (Fig 4A panel)",
                            categories=rows, height_mm=HEIGHT_MM), SERIES)
fig.update_traces(marker_size=MARKER_SIZE)
fig.update_xaxes(range=X_RANGE)
fig.update_layout(width=ns.mm(WIDTH_MM), height=ns.mm(HEIGHT_MM)); fig.show()
display(tw.corrected_table())
'''),
    ]


def write(name, cells):
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "cpm-cpg0029", "language": "python", "name": "cpm-cpg0029"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"c{i:02d}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    (HERE / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", HERE / name)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args == ["--key-figures"]:
        write("key_figures.ipynb", key_figures_notebook())
    elif args and args[0] == "--own-features":
        for name in args[1:]:
            write(name, OWN_FEATURES[name]())
    else:
        for name in args or PUBLISHED_NOTEBOOKS:
            write(name, PUBLISHED_NOTEBOOKS[name]())
