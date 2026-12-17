"""Write the cpg0039 notebooks (plain Python, no dependencies).

    python build_3way_notebooks.py [name.ipynb ...]   # write the notebooks (no outputs)
    python build_3way_notebooks.py --summaries        # only refresh the summary cells of executed ones

Each notebook is the authors' notebook of the same name (or, for Fig 3C/3D and 4E/4F, our own
notebook calling the authors' helpers) run on three series instead of one: the analysis lines are
the authors', unchanged, inside a loop over the series; every other change is marked
`# CellPaintMONO:`. Helpers: `three_way_cpg0039.py`. Kernel `cpm-cpg0039`. Run the notebooks in
the order of NOTEBOOKS below: later ones read lists the earlier ones write.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text, id=None):
    cell = {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}
    if id:
        cell["id"] = id
    return cell


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


# ---------------------------------------------------------------------------------- shared text

SETUP_3WAY = '''
# CellPaintMONO: three-way helpers (series paths, checks, figures in the 2026_10_27 style)
import warnings, logging
warnings.filterwarnings('ignore')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)  # the authors ask for Open Sans / Arial, absent here
import plotly.io as pio
from IPython.display import display, Markdown
import three_way_cpg0039 as tw
from three_way_cpg0039 import FULL, FULL3, SUBSET, PREDICTED, SERIES_ORDER, LABELS
pio.renderers.default = "notebook_connected+plotly_mimetype"
pd.set_option("display.max_rows", 500, "display.max_columns", 50, "display.width", 250, "display.max_colwidth", 70)
'''

AGNP_SERIES_MD = '''
**Series** (colours of the 2026_10_27 figure style)

| Series | AgNP profiles read |
|---|---|
| Original (full), green | the published `2_FeatSelect_negconNonTrAndAgNP_pycombat.csv`: 3 plates × 60 wells (Ag40, Ag100, DMSO, Non-treated), 16 fields per well, 339 features |
| Original (subset), orange | our CellProfiler run on the raw subset images → our PROFILING step (per-well mean, per-plate robust normalisation to negcon) → the authors' feature selection and pyComBat (`profiling/prepare_figure_inputs.py`): 413 features |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields: 431 features |

The AgNP subset is 30 wells per plate (Ag100 at all 8 doses, 3 wells each, plus 6 Non-treated
wells), 3 plates, 4 of the 16 fields of each well. Every Ag100 and Non-treated well of the paper is
in it (9 per dose, 18 Non-treated), so for Ag100 vs Non-treated the three series cover **the same
wells**; Original (full) also has Ag40 and DMSO wells, which were part of its normalisation,
feature selection and pyComBat but are not used in these figures.
The normalisation reference ("negcon") follows the published figure file: on 211015 and 211020
the 6 Non-treated wells plus the lowest dose of each particle, 12 wells per plate (platemaps:
`profiling/platemaps_agnp_figure/`). The subsets hold 9 of these 12 (6 Non-treated + 3 lowest Ag100).

**Plate 211008 (deviation D-39-1, `docs/downstream_deviations.md`, 2026-12-16).** In the published
figure file, 211008's reference is its 6 **DMSO** wells plus the lowest Ag40 and Ag100 doses, while
the authors' own deposited platemap for that plate (`platemap_agnp1`) marks the Non-treated wells
as the controls, as on the other two plates. The subsets contain no DMSO or Ag40 wells, so with the
figure file's labels 211008 would be normalised to only 3 wells (the lowest Ag100 dose); its
normalised values then blew up (e.g. a negcon spread 50 times smaller than on the other plates) and
drove most of the Fig 3B differences between the two subsets. **In both subsets 211008 is therefore
normalised to its 6 Non-treated wells + the 3 lowest-Ag100 wells (9 wells, the rule of the other two
plates).** Original (full) keeps the published file unchanged.

Checks passed before this notebook: our steps remake the published AgNP file (338 of 339
features, values to 5e-13; the one difference is a tie between two identical columns).
'''

DILI_SERIES_MD = '''
**Series** (colours of the 2026_10_27 figure style)

| Series | DILI profiles read |
|---|---|
| Original (full), 5 plates, green | the published `2023_2022_DILI_normalized_to_negcon_feature_selected_pycombat.csv`: 261 wells on 5 plates (three 2022, two 2023), 25 fields per well, 456 features (decision D5) |
| Original (full), 3 plates, light green | the same file, only the 141 wells of the three 2022 plates (220607, 220608, 220617) |
| Original (subset), orange | our CellProfiler run on the raw subset images of the three 2022 plates → our PROFILING step (per-well median, per-plate robust normalisation to negcon) → the authors' feature selection and pyComBat (`profiling/prepare_figure_inputs.py`): 141 wells, 481 features |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields: 141 wells, 497 features |

The subsets cover only the three 2022 plates: the raw images of the two 2023 plates
(231006, 231011) are lost (the authors confirmed they could not find them). They hold every Fig 4
well of those plates, imaged at 4 of 25 fields. To compare like with like, every number is also
given for **Original (full) restricted to the three 2022 plates** (its profiles were still
normalised, selected and batch-corrected together with the 2023 plates).

In Original (subset), 11 vesicle-shape (Zernike) features are blank in 2 etoposide wells of plate
220607 (B9, B10). The wells do have vesicles (5,864 and 6,373 in Original (subset)), but CellProfiler
leaves a cell's mean vesicle Zernike value blank if any one of its vesicles has no Zernike value; the
vesicles are tiny (median 14 pixels), so only about 9 % of cells get a value at all (MicroSplit
(subset): 23 %, its predicted vesicles are fewer and larger), and in B9/B10 none did. pyComBat refuses
blanks, so in each series' own feature list these features were left out before pyComBat
(`*_blank_features.csv`; Original (subset) only, MicroSplit (subset) has none).

Checks passed before this notebook: our steps remake the published DILI plate 220607 exactly
(largest difference 1e-10); the authors' feature selection + pyComBat remake their 5-plate
pyComBat file (456 of 456 features, values to 4e-8).
'''

RANDOM_MD = '''
**Randomness.** The authors' code fixes every seed (random forest `random_state=0`, train/test split
`random_state=42`, UMAP `random_state=0`, t-SNE `random_state=42`), so their "100 iterations" are 100
copies of the same run and every number here is repeatable. The same seeds are used for all
series. To show how much a number depends on the seed, the seed-spread cells repeat the step with
seeds 0–9 (the authors' helper, with only the seed replaced: `tw.rf_seed`), and give the range.
'''

PUBFEAT_MD = '''
**Published feature list version of the subsets.** Some figures need named features of the published
file, or the same features as Original (full). Each subset's own feature selection keeps only 1–2 of
the paper's 8 Fig 3B features (and neither keeps the Fig 3C feature), and a UMAP fitted on Original
(full) can only place profiles that have its features. So for those figures the subsets are re-made
from their normalised profiles with the **features of the published file** (339 AgNP / 456 DILI)
instead of their own selection, then pyComBat by plate with the authors' `pycombat_generator`
(`tw.prepare_published_feature_inputs`, files under `three_way/<series>/published_features/`). Each
figure says which version it uses.

**Same features in both subsets, every well kept (deviation D-39-2, 2026-12-16).** A published feature
is left out of **both** subsets if it is blank in any well of either subset (pyComBat refuses blanks),
or if either subset has a value beyond ±500 (the authors' `drop_outliers` rule, cut-off 500, which
their own feature selection applies but which imposing a fixed list would skip). Before, a blank
feature removed the *wells* (Original (subset) lost etoposide B9/B10 while MicroSplit (subset) kept
them) and wild values (up to 238,938) stayed in. The features left out are listed in
`published_features_dropped.csv` and in the table below.
'''


def setup(authors_imports):
    head = "import warnings; warnings.filterwarnings('ignore')  # CellPaintMONO: hide library deprecation warnings\n"
    return code(head + authors_imports.strip("\n") + "\n" + SETUP_3WAY)


# ---------------------------------------------------------------------------------- Fig 3A

def tsne_notebook():
    return [
        md('''
# cpg0039 — Fig 3A (AgNP t-SNE), three-way

The authors' `livecellpainting/notebooks/Figure3_AgNP/tSNE.ipynb`, run on three series. Analysis:
the authors' `combat_util.tsne_generator` (100 runs, mean ± SD) and `plot_tsne`, unchanged, in the
"Paper revision 16/02/2025" form (Ag100 + Non-treated, perplexity 60). The Ag40 parts are not
repeated (no Ag40 wells in the subsets, inventory category (c)); the earlier Ag100-only cell
(perplexity 30, no Non-treated) is also left out to keep the run time down (each call is 100
identical t-SNE runs). This notebook also carries the AgNP **feature-selection check** and the
**cell counts** for all Fig 3 notebooks.
'''),
        md(AGNP_SERIES_MD),
        md(RANDOM_MD),
        setup('''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import pycytominer
import os
import sys

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)

from umap import UMAP
from scripts_notebooks_fossa.pycombat_umap import combat_util
from combat.pycombat import pycombat
'''),
        md('''
## 1. Inputs

The published-feature-list version of the subsets is made here (used by `Fold_change_3way`,
`Fig3CD_statistics_3way`, `UMAP_Plots_3way` and `HDBSCAN_3way`). Not used for the t-SNE: each series'
t-SNE runs on its own profiles, as the authors' notebook does.
'''),
        md(PUBFEAT_MD),
        code('''
display(tw.agnp_negcon_counts())
made = tw.prepare_published_feature_inputs()
display(made)
display(tw.published_features_dropped())
pd.DataFrame([{"series": LABELS[s], "file": str(tw.agnp_path(s)), "wells": len(d), "features": len(tw.features(d))}
              for s in SERIES_ORDER for d in [tw.read_agnp(s)]])
'''),
        md('''
## 2. Feature-selection check (AgNP)

Each series ran the authors' feature selection (`2_AggAnnNormFeat.ipynb` cell 28: correlation
threshold, variance threshold, drop columns with blanks, drop outliers above 500) on its own three
plates. Which rule removed each feature is recomputed here with the authors' pycytominer (0.2.0) on
each series' table before selection. For Original (full) that table is not published; it is remade
by the proven route (backend per-well means + figure labels + per-plate robust normalisation),
which gives 338 of the 339 published features: the published file keeps
`Cytoplasm_AreaShape_BoundingBoxMinimum_X` where the remake keeps its identical twin
`Cells_AreaShape_BoundingBoxMinimum_X`, so the rule listed for that pair in Original (full) is from the remake.

Rules: `correlation_threshold` (a near-copy of another feature, Pearson r > 0.9; one feature of each
correlated group is kept, so small changes in the data can swap which one), `variance_threshold`
(almost no variation), `drop_na_columns` (blank in more than 5 % of wells), `drop_outliers`
(a value above 500 in some well).
'''),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp")
'''),
        md('', id="sum-fs"),
        md('''
## 3. Cells per well (Ag100 + Non-treated wells)

`Metadata_Object_Count` of each series' profile file (cells measured in the well). The subsets image
4 of 16 fields per well, so their wells hold about a quarter of the cells: first as measured, then
with the subsets scaled to a whole well (× 16/4). Original (full) wells have 9–16 usable fields
(`Metadata_Site_Count`; mean given below), so the scaling is approximate.
'''),
        code('''
counts = tw.cell_counts("agnp")
print("Original (full) fields per well: mean", round(counts.loc[counts.series == FULL, "fields"].mean(), 1),
      "min", counts.loc[counts.series == FULL, "fields"].min())
display(tw.cell_count_table(counts))
tw.cell_count_figure(counts, tw.AG100_ORDER[1:] + ["Non-treated"], "Cells per well, Ag100 and Non-treated wells").show()
'''),
        md('', id="sum-cells"),
        md('''
## 4. Fig 3A: the authors' t-SNE, per series

The authors' cells (inputs, `col_generator`, the revision `query`, `tsne_generator` with perplexity
60 and 100 runs, `plot_tsne` with error bars, `tsne_divergence`), unchanged, once per series.
'''),
        code('''
n_neighbors_input = 15
min_dist_input = 0.5
metric = 'cosine'
hover_list = ['Metadata_Plate','Metadata_Well', 'Metadata_Compound', 'Metadata_NPSize_nm', 'Metadata_Concentration_uM']
number_of_iterations=100
'''),
        code('''
tsne_results = {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    myfile = str(tw.agnp_path(series))  # CellPaintMONO: path
    print('Filename', myfile)
    df = pd.read_csv(myfile)

    cols_to_join = ["Metadata_Compound", "Metadata_NPSize_nm"]
    df, new_col = combat_util.col_generator(df, cols_to_join = cols_to_join)

    df_100 = df.query("Metadata_NPSize_nm == 100.0 or Metadata_NPSize_nm == 0.0 and Metadata_Compound != 'DMSO'").reset_index(drop=True)
    print(df_100["Metadata_NPSize_nm"].unique(), len(df_100), "wells")

    X, plot_tsne = combat_util.tsne_generator(df_100, perplexity=60, n_components = 2, metric=metric, iterate=True, number_runs=number_of_iterations)
    combat_util.plot_tsne(plot_tsne, color_col='Metadata_Concentration_uM',
                        #   split_df = False, split_column = None, np = None,
                          hover_cols=hover_list,
                        #   size=True, size_col = "Metadata_concentration_uM",
                          x="0", y="1",
                          error_x="x_err", error_y="y_err",
                          discrete=True
                          )
    combat_util.tsne_divergence(X, range=65)
    tsne_results[series] = (X, plot_tsne)  # CellPaintMONO: keep each series' result
'''),
        md('''
## 5. Fig 3A, three-way

One map per series (t-SNE cannot place new wells into an existing map, so plan decision D4 does not
apply; the three maps are compared by numbers, not by position). Colour = dose (the authors' Plasma
scale), outline = series.

Number per series: **same-dose neighbour %** = share of wells whose nearest other well on the map
has the same dose (Non-treated counts as a dose). With 9 doses, chance is about 11–20 %. Also: the
largest SD over the 100 runs (0 means the 100 runs were identical).
'''),
        code('''
fig = tw.tsne_figure({s: r[1] for s, r in tsne_results.items()}, "Ag100 and Non-treated wells, t-SNE (Fig 3A)")
fig.show()
nn = pd.DataFrame([{"series": LABELS[s], "wells": len(r[1]),
                    "same-dose neighbour % (seed 42)": round(tw.neighbour_same_group(r[1], "Metadata_Concentration_uM"), 1),
                    "largest SD over the 100 runs": float(r[1][["x_err", "y_err"]].max().max())}
                   for s, r in tsne_results.items()])
nn
'''),
        md('''
### Seed spread

The same t-SNE (`TSNE(n_components=2, perplexity=60)`, the call inside `tsne_generator`; its `metric`
argument is not passed on, so t-SNE uses Euclidean distance) with `random_state` 0–9 instead of 42,
one run each (the authors' 100 runs with one seed are identical, so one run is the same map).
'''),
        code('''
from sklearn.manifold import TSNE
rows = []
for s, (X, plot_tsne) in tsne_results.items():
    for seed in range(10):
        emb = TSNE(n_components=2, random_state=seed, perplexity=60).fit_transform(X)
        d = plot_tsne.assign(**{"0": emb[:, 0], "1": emb[:, 1]})
        rows.append({"series": s, "seed": seed, "nn": tw.neighbour_same_group(d, "Metadata_Concentration_uM")})
spread = pd.DataFrame(rows)
nn["same-dose neighbour %, seeds 0–9"] = [tw.spread_text(spread.loc[spread.series == s, "nn"].round(1)) for s in tsne_results]
nn
'''),
        md('', id="sum-tsne"),
    ]


# ---------------------------------------------------------------------------------- Fig 3B RF

RF_AUTHORS_IMPORTS = '''
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import sys
import os

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)

# CellPaintMONO: version fix. This notebook unpacks four values from random_forest_iterations and its
# saved output prints 'Mean Testing Accuracy': only the helper at scripts_notebooks_fossa 8f3e508 does that
# (the HEAD ed1ae52 helper returns three values). So the 8f3e508 file is imported (pristine copy).
from scripts_notebooks_fossa_8f3e508.machine_learning import random_forest_utils
'''


def rf_notebook():
    return [
        md('''
# cpg0039 — Fig 3B, random-forest half (Ag100), three-way

The authors' `livecellpainting/notebooks/Figure3_AgNP/Random_Forest.ipynb`, run on three series:
Non-treated vs Ag100 0.556 + 1.111 µM, `random_forest_iterations` (100 iterations, 100 trees,
depth 5, the 8f3e508 helper the figure was made with: 75 % / 25 % train/test split), top 30
features by importance. The Ag40 part is not repeated (no Ag40 wells in the subsets). Each series
runs on its **own** profiles (its own feature selection). The lists are written to
`three_way/<series>/feature_importance/random_forest/` for `Compare_RandomForest_Morpheus_3way`.
'''),
        md(AGNP_SERIES_MD),
        md(RANDOM_MD),
        setup(RF_AUTHORS_IMPORTS),
        md('''
## Feature-selection check (AgNP)

Same table as in `tSNE_3way.ipynb` (details and rules there). The random forest can only rank
features its series kept.
'''),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)
print("Of the paper's 8 Fig 3B features, kept by:",
      {LABELS[s]: sum(f in tw.features(tw.read_agnp(s)) for f in tw.PUB8) for s in SERIES_ORDER})
'''),
        md('## Random forest per series (the authors\' cells, unchanged, inside a loop)'),
        code('''
rf_results, accuracies = {}, {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    myfile = str(tw.agnp_path(series))  # CellPaintMONO: path
    print('Filename', myfile)
    df = pd.read_csv(myfile)

    #Select which Metadata cols to join and paste into cols_to_join
    #new_col is the col name we are using later
    cols_to_join = ["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"]

    df, new_col = random_forest_utils.col_generator(df, cols_to_join = cols_to_join)

    # Ag100
    ## Same grouping that I did for morpheus for comparison
    list_filter=['Non-treated 0.0 0.0','AgNP 100.0 0.556', 'AgNP 100.0 1.111']
    df_filtered = df.query(f'{new_col} in {list_filter}').reset_index(drop=True)

    X, all_feature_importances, aggregate_feature_importances, model = random_forest_utils.random_forest_iterations(df_filtered,
                                                                        target = 'Metadata_Compound',
                                                                        # ccp = 0.08,
                                                                        n_estimators=100,
                                                                        max_depth=5,
                                                                        number_iterations=100
                                                                        # slice = True, column_slice = "Metadata_Time", slice_to_value = 1
                                                                        )
    feat_importance_sd = np.std(all_feature_importances, axis=0)
    feature_ranking = np.argsort(aggregate_feature_importances)[::-1]
    features=[]
    importance=[]
    importance_sd=[]
    for i, feature_index in enumerate(feature_ranking):
            if i < 30:
                    # print(f"{X.columns[feature_index]}: {aggregate_feature_importances[feature_index]}")
                    features.append(X.columns[feature_index])
                    importance.append(aggregate_feature_importances[feature_index])
                    importance_sd.append(feat_importance_sd[feature_index])
    df_results = pd.DataFrame(list(zip(features, importance, importance_sd)), columns=['features', 'importance', 'importance_sd'])

    fig, ax = plt.subplots()
    df_results.sort_values(by=['importance'],ascending=True).plot.barh(x='features', y='importance', yerr='importance_sd', ax=ax,align="center")
    ax.set_title(f"Feature importances (100 iterations), {LABELS[series]}")  # CellPaintMONO: series in the title
    ax.set_xlabel("Feature importance")
    fig.set_size_inches(18.5, 10.5)
    plt.show()

    ## Save shap values and features to df and export
    experiment="Ag100_highestconc_nontreated"
    output = str(tw.THREE_WAY / series / "feature_importance" / "random_forest")  # CellPaintMONO: path
    os.makedirs(output, exist_ok=True)  # CellPaintMONO: path
    filename = f"{experiment}.csv"
    out = os.path.join(output, filename)
    df_results.to_csv(out, index=False)
    rf_results[series] = df_results  # CellPaintMONO: keep each series' result
    rankings = pd.Series(aggregate_feature_importances, index=X.columns)  # CellPaintMONO: all features, for the figure
    accuracies[series] = rankings
'''),
        md('''
## Comparison

Top-30 lists: how many features two series share, and how many of the paper's 8 Fig 3B features
each series' top 30 holds (and how many of the 8 it kept at all).
'''),
        code('''
lists = {s: set(r["features"]) for s, r in rf_results.items()}
rows = []
for s in SERIES_ORDER:
    kept = tw.features(tw.read_agnp(s))
    rows.append({"series": LABELS[s], "features ranked": len(kept),
                 "paper's 8 kept by the series": sum(f in kept for f in tw.PUB8),
                 "paper's 8 in its top 30": len(lists[s] & set(tw.PUB8)),
                 "top 30 shared with Original (full)": len(lists[s] & lists[FULL]),
                 "top 30 shared with the other subset": len(lists[s] & lists[PREDICTED if s == SUBSET else SUBSET]) if s != FULL else None})
rf_table = pd.DataFrame(rows)
rf_table
'''),
        code('''
# Features in the top 30 of more than one series
union = sorted(set().union(*lists.values()))
membership = pd.DataFrame({LABELS[s]: [f in lists[s] for f in union] for s in SERIES_ORDER}, index=union)
membership["paper's 8"] = [f in tw.PUB8 for f in union]
membership[membership.iloc[:, :3].sum(axis=1) > 1].sort_values(list(membership.columns[:3]), ascending=False)
'''),
        code('''
import plotly.graph_objects as go
imp = pd.DataFrame({s: accuracies[s].reindex(tw.PUB8) for s in SERIES_ORDER})
fig = go.Figure()
for s in SERIES_ORDER[::-1]:
    fig.add_bar(y=[tw.readable(f) for f in tw.PUB8], x=imp[s], orientation="h", name=LABELS[s],
                marker=dict(color=tw.color(s, 0.5), line=dict(color=tw.color(s), width=tw.ns.LINE_PT)))
fig.update_layout(title="Random-forest importance of the paper's 8 Fig 3B features",
                  barmode="group", legend_traceorder="reversed", margin=dict(l=tw.ns.mm(4), r=tw.ns.mm(3), t=tw.ns.mm(12), b=tw.ns.mm(18)))
fig.update_xaxes(title="Mean feature importance (100 iterations)")
tw.ns.legend_below(fig, below_mm=10, height_mm=75)
fig.update_layout(width=tw.ns.mm(180), height=tw.ns.mm(75))
tw.subtitle(tw.ns.apply(fig), "No bar: the series did not keep the feature, or its importance is 0.", above_mm=2).show()
'''),
        md('''
### Seed spread

`random_forest_iterations` with the forest and split seeds replaced by 0–9 (`tw.rf_seed`), one
iteration per seed: with a fixed seed all 100 iterations are the same model, so one iteration gives
the same ranking (checked below for the authors' seeds).
'''),
        code('''
def ranked(df_, n=30):
    X_, allfi, agg, _ = random_forest_utils.random_forest_iterations(df_, target='Metadata_Compound', n_estimators=100,
                                                                    max_depth=5, number_iterations=1)
    return [X_.columns[i] for i in np.argsort(agg)[::-1][:n]]

data = {}
for s in SERIES_ORDER:
    df, new_col = random_forest_utils.col_generator(tw.read_agnp(s), cols_to_join=["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"])
    data[s] = df.query(f"{new_col} in ['Non-treated 0.0 0.0','AgNP 100.0 0.556', 'AgNP 100.0 1.111']").reset_index(drop=True)
notes = []
with tw.quiet():
    for s in SERIES_ORDER:
        X_, _, agg1, _ = random_forest_utils.random_forest_iterations(data[s], target='Metadata_Compound', n_estimators=100, max_depth=5, number_iterations=1)
        tie = np.sort(agg1)[::-1]
        notes.append(f"{LABELS[s]}: largest importance difference, 1 vs 100 iterations: {np.abs(agg1 - accuracies[s].reindex(X_.columns).to_numpy()).max():.1e}; "
              f"importance of rank 30 = {tie[29]:.4f}, features with exactly that importance: {int(np.isclose(agg1, tie[29], rtol=0, atol=1e-12).sum())}")
print("\\n".join(notes))
rows = []
with tw.quiet():
    for seed in range(10):
        with tw.rf_seed(random_forest_utils, seed):
            top = {s: set(ranked(data[s])) for s in SERIES_ORDER}
        for s in SERIES_ORDER:
            rows.append({"series": s, "seed": seed, "pub8": len(top[s] & set(tw.PUB8)), "shared_full": len(top[s] & top[FULL])})
spread = pd.DataFrame(rows)
rf_table["paper's 8 in top 30, seeds 0–9"] = [tw.spread_text(spread.loc[spread.series == s, "pub8"]) for s in SERIES_ORDER]
rf_table["top 30 shared with Original (full), seeds 0–9"] = [tw.spread_text(spread.loc[spread.series == s, "shared_full"]) for s in SERIES_ORDER]
rf_table
'''),
        md('', id="sum-rf"),
    ]


# ---------------------------------------------------------------------------------- Fig 3B compare

def compare_notebook():
    return [
        md('''
# cpg0039 — Fig 3B Venn (random forest ∩ Morpheus, Ag100), three-way

The authors' `livecellpainting/notebooks/Figure3_AgNP/Compare_RandomForest_Morpheus.ipynb`, run on
three series: the features in both the random-forest top 30 (`Random_Forest_3way.ipynb`, run it
first) and the Morpheus marker-selection list. The Morpheus lists come from Morpheus's own code
run headless (`morpheus/`, "Marker Selection", T-Test, 15 per direction = 30 per list, as in our A3
notebook `Morpheus_marker_selection.ipynb`); the authors used the web tool and recorded no settings.

**Known before:** on Original (full) this gives 18 matching features (5 of the paper's 8), not the
published 8; no Morpheus setting tried reproduces the 8 (`REPRODUCTION_CHECK.md`). So the three-way
comparison is between our re-selections, and Original (full) is our re-selection too, not the paper's list.
'''),
        md(AGNP_SERIES_MD),
        setup('''
import matplotlib.pyplot as plt
from matplotlib_venn import venn2
import pandas as pd
import numpy as np
import sys
import os

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)

from scripts_notebooks_fossa.machine_learning import random_forest_utils
'''),
        md('## Feature-selection check (AgNP; details in `tSNE_3way.ipynb`)'),
        code('fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)'),
        md('''
## 1. Morpheus lists (Non-treated vs Ag100 0.556 + 1.111 µM, same wells as the random forest)
'''),
        code('''
from scripts_notebooks_fossa_8f3e508.machine_learning import random_forest_utils as rf_old
morph_scores = {}
for s in SERIES_ORDER:
    df, new_col = rf_old.col_generator(tw.read_agnp(s), cols_to_join=["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"])
    d = df.query(f"{new_col} in ['Non-treated 0.0 0.0','AgNP 100.0 0.556', 'AgNP 100.0 1.111']").reset_index(drop=True)
    feats = tw.features(d)   # the features the random forest sees (= infer_cp_features)
    m = tw.morpheus(d, feats, "Metadata_Compound", "AgNP", "Non-treated", 15)
    morph_scores[s] = m
    kept = m[m.selected == 1].sort_values("score", ascending=False)
    out = tw.THREE_WAY / s / "feature_importance" / "morpheus"
    out.mkdir(parents=True, exist_ok=True)
    kept[["feature", "score"]].to_csv(out / "Ag100_highestconc_nontreated.csv", index=False)
    print(LABELS[s], len(d), "wells,", len(feats), "features,", len(kept), "selected")
'''),
        md('## 2. The authors\' comparison and Venn diagram, per series'),
        code('''
plt.rcParams['font.sans-serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.monospace'] = ['Open Sans', 'Arial', 'sans-serif']
matches = {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    path = str(tw.THREE_WAY / series / "feature_importance")  # CellPaintMONO: path
    experiment = "Ag100_highestconc_nontreated"

    # Open feature importance df's
    morpheus=pd.read_csv(os.path.join(path, "morpheus", f"{experiment}.csv"))  # CellPaintMONO: path separator
    rf=pd.read_csv(os.path.join(path, "random_forest", f"{experiment}.csv"))  # CellPaintMONO: path separator
    # Convert to list
    list_morpheus = morpheus['feature'].to_list()
    list_rf = rf['features'].to_list()
    # Find matching values
    matching_values = [value for value in list_rf if value in list_morpheus]
    print(sorted(matching_values))

    # Plot venn
    set1 = set(list_morpheus)
    set2 = set(list_rf)
    # Find matching and non-matching values
    matching_values = set1.intersection(set2)
    non_matching_values_list1 = set1 - matching_values
    non_matching_values_list2 = set2 - matching_values
    # Create a Venn diagram
    venn_labels = {'100': f'List 1\\n{non_matching_values_list1}',
                   '010': f'List 2\\n{non_matching_values_list2}',
                   '110': f'Matching\\n{matching_values}'}

    v = venn2(subsets=[len(non_matching_values_list1), len(non_matching_values_list2), len(matching_values)],
          set_labels=('Morpheus', 'Random Forest'),
          set_colors=('skyblue', 'lightgreen'),
          alpha=0.8,
          normalize_to=1.0,
        #   subset_label_formatter=lambda x: venn_labels[x]
          )

    for t in v.set_labels:
      t.set_fontsize(17)
    for t in v.subset_labels:
      t.set_fontsize(17)

    # Display the plot
    plt.title(f"Feature importance\\n Ag100 highest concentration vs Non-treated\\n{LABELS[series]}", fontsize=17)  # CellPaintMONO: series in the title
    # plt.savefig("Ag100.svg")  # CellPaintMONO: figure files are not written (figures stay inline until the user approves them)
    plt.show()
    matches[series] = sorted(matching_values)  # CellPaintMONO: keep each series' result
'''),
        md('''
## 3. Three-way comparison

Counts of the Venn per series, how many matching features two series share, and the paper's 8.
The matching lists are saved (`three_way/checks/fig3B_matching_features.csv`) for `Fold_change_3way`.
'''),
        code('''
import plotly.graph_objects as go
rows = []
for s in SERIES_ORDER:
    m = set(pd.read_csv(tw.THREE_WAY / s / "feature_importance/morpheus/Ag100_highestconc_nontreated.csv")["feature"])
    r = set(pd.read_csv(tw.THREE_WAY / s / "feature_importance/random_forest/Ag100_highestconc_nontreated.csv")["features"])
    rows.append({"series": LABELS[s], "Morpheus only": len(m - r), "both (matching)": len(m & r), "random forest only": len(r - m),
                 "paper's 8 among matching": len(m & r & set(tw.PUB8)),
                 "matching shared with Original (full)": len(set(matches[s]) & set(matches[FULL])),
                 "matching shared with the other subset": len(set(matches[s]) & set(matches[PREDICTED if s == SUBSET else SUBSET])) if s != FULL else None})
venn_table = pd.DataFrame(rows)
display(venn_table)
pd.DataFrame([{"series": s, "feature": f} for s, l in matches.items() for f in l]).to_csv(tw.CHECKS / "fig3B_matching_features.csv", index=False)

fig = go.Figure()
for part, alpha in [("Morpheus only", 0.25), ("both (matching)", 0.9), ("random forest only", 0.5)]:
    fig.add_bar(x=venn_table["series"], y=venn_table[part], name=part, text=venn_table[part].astype(int).astype(str), textposition="inside",
                marker=dict(color=[tw.color(s, alpha) for s in SERIES_ORDER], line=dict(color=[tw.color(s) for s in SERIES_ORDER], width=tw.ns.LINE_PT)))
fig.update_layout(barmode="stack", title="Fig 3B Venn counts per series",
                  margin=dict(l=tw.ns.mm(12), r=tw.ns.mm(2), t=tw.ns.mm(14), b=tw.ns.mm(10)), showlegend=False)
fig.update_yaxes(title="Number of features")
fig.update_layout(width=tw.ns.mm(120), height=tw.ns.mm(80))
tw.subtitle(tw.ns.apply(fig), "Morpheus 15 + 15 vs random-forest top 30. Bottom: Morpheus only;<br>"
            "middle (dark): in both lists (matching); top: random forest only.", above_mm=2).show()
'''),
        code('''
union = sorted(set().union(*map(set, matches.values())))
member = pd.DataFrame({LABELS[s]: [f in matches[s] for f in union] for s in SERIES_ORDER}, index=union)
member["paper's 8"] = [f in tw.PUB8 for f in union]
member.sort_values(list(member.columns), ascending=False)
'''),
        md('''
### Seed spread of the number of matching features

Morpheus is a t-test (no randomness); the random-forest list is recomputed with seeds 0–9
(`tw.rf_seed`, one iteration per seed, see `Random_Forest_3way`).
'''),
        code('''
rows = []
with tw.quiet():
    for s in SERIES_ORDER:
        df, new_col = rf_old.col_generator(tw.read_agnp(s), cols_to_join=["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"])
        d = df.query(f"{new_col} in ['Non-treated 0.0 0.0','AgNP 100.0 0.556', 'AgNP 100.0 1.111']").reset_index(drop=True)
        m = set(morph_scores[s].loc[morph_scores[s].selected == 1, "feature"])
        for seed in range(10):
            with tw.rf_seed(rf_old, seed):
                X_, _, agg, _ = rf_old.random_forest_iterations(d, target='Metadata_Compound', n_estimators=100, max_depth=5, number_iterations=1)
            r = set(X_.columns[i] for i in np.argsort(agg)[::-1][:30])
            rows.append({"series": s, "seed": seed, "n": len(m & r), "pub8": len(m & r & set(tw.PUB8))})
spread = pd.DataFrame(rows)
venn_table["matching, seeds 0–9"] = [tw.spread_text(spread.loc[spread.series == s, "n"]) for s in SERIES_ORDER]
venn_table["paper's 8 among matching, seeds 0–9"] = [tw.spread_text(spread.loc[spread.series == s, "pub8"]) for s in SERIES_ORDER]
venn_table
'''),
        md('', id="sum-venn"),
    ]


# ---------------------------------------------------------------------------------- Fig 3B bars

FOLD_AUTHORS = '''
    # Define a list of filters to select specific groups
    list_filter = ['Non-treated 0.0 0.0', 'AgNP 100.0 0.556', 'AgNP 100.0 1.111']

    # Extract metadata columns from the DataFrame
    metadata = [x for x in df.columns if "Metadata" in x]

    # Set parameters for the plot
    left = -7
    right = 6
    trt = "AgNP"
    negcon = "Non-treated"
    groupby_col = "Metadata_Compound"
    title = f"{len(feats_to_plot)} matching features, {LABELS[series]}"  # CellPaintMONO: series in the title

    # Concatenate metadata columns and selected features for plotting
    test = pd.concat([df[metadata], df[feats_to_plot]], axis="columns")

    # Filter the DataFrame based on the specified list of filters
    to_groupby = df.query(f'{new_col} in {list_filter}').reset_index(drop=True)

    # Group by the specified column and calculate the median
    gb = to_groupby.groupby([groupby_col]).median()

    # Select the features to plot
    to_plot = gb[feats_to_plot]

    # Calculate the difference between treatment and negative control
    y = to_plot.loc[trt] - to_plot.loc[negcon]
    fold_change[series] = y.copy()  # CellPaintMONO: keep each series' values (before the sort / renaming below)

    # Sort the values in ascending order for better visualization
    y.sort_values(ascending=True, inplace=True)

    # replace channels names
    y.index = y.index.str.replace("CorrPI", "AO-Red").str.replace("CorrGFP", "AO-Green")

    # Set the ggplot style
    plt.style.use("default")
    plt.figure(figsize=(10, 6))
    plt.barh(y=y.index, width=y, edgecolor='black', linewidth=1, alpha=0.9, color=color_bars)
    plt.xlabel('AgNP fold change related to negative control (0)', fontsize=17)
    plt.title(title, fontsize=20)
    plt.xlim(left, right)
    plt.tick_params(axis='both', labelsize=17)
    # plt.savefig("Ag100.svg")  # CellPaintMONO: figure files are not written (figures stay inline until the user approves them)
    plt.show()
'''


def fold_notebook():
    return [
        md('''
# cpg0039 — Fig 3B bars (AgNP fold change), three-way

The authors' `livecellpainting/notebooks/Figure3_AgNP/Fold_change.ipynb`, run on three series: for
each feature, median of the Ag100 0.556 + 1.111 µM wells minus median of the Non-treated wells (the
profiles are already robust z-scores against the controls, so this is a difference, which the
authors call fold change). The Ag40 part is not repeated (no Ag40 wells in the subsets).

Two versions:
1. **the paper's 8 features** (typed into the authors' notebook). The subsets' own files keep only
   1–2 of them, so the subsets are read from their **published feature list** version (below);
2. **each series' own matching features** (random forest ∩ Morpheus, `Compare_RandomForest_Morpheus_3way`),
   each from the series' own file.
'''),
        md(AGNP_SERIES_MD),
        md(PUBFEAT_MD),
        setup('''
import pandas as pd
import numpy as np
import plotly.express as px
import pycytominer
import seaborn as sns
import matplotlib.pyplot as plt

import sys

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)
from scripts_notebooks_fossa.individual_feature_and_statistics import feat_stat
'''),
        md('## Feature-selection check (AgNP; details in `tSNE_3way.ipynb`)'),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)
pd.DataFrame({LABELS[s]: [f in tw.features(tw.read_agnp(s)) for f in tw.PUB8] for s in SERIES_ORDER},
             index=tw.PUB8).rename_axis("paper's 8 Fig 3B features: kept by the series' own selection?")
'''),
        code('''
SMALL_SIZE = 10
MEDIUM_SIZE = 12
BIGGER_SIZE = 14
BB = 18
BBB=20

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=MEDIUM_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=BBB)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=BBB)    # fontsize of the tick labels
plt.rc('ytick', labelsize=BBB)    # fontsize of the tick labels
plt.rc('legend', fontsize=BIGGER_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

# Load the font from file and set it as the default for text elements
plt.rcParams['font.sans-serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.monospace'] = ['Open Sans', 'Arial', 'sans-serif']

color_bars = '#CFFFFF'
'''),
        md('## 1. The paper\'s 8 features (subsets: published feature list version)'),
        code('''
fold_change = {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    myfile = str(tw.agnp_path(series, variant="published_features"))  # CellPaintMONO: path (subsets: published feature list)
    print('Filename', myfile)
    df = pd.read_csv(myfile)
    cols_to_join = ["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"]
    df, new_col = feat_stat.col_generator(df, cols_to_join = cols_to_join)

    # Ag100
    feats_to_plot=['Cytoplasm_AreaShape_Solidity',
     'Cytoplasm_Intensity_IntegratedIntensity_CorrPI',
     'Cytoplasm_Texture_Contrast_CorrPI_5_02_256',
     'Cytoplasm_Texture_Entropy_CorrPI_20_03_256',
     'Cytoplasm_Texture_Entropy_CorrPI_5_02_256',
     'Nuclei_AreaShape_SpatialMoment_1_3',
     'Nuclei_Granularity_6_CorrGFP',
     'Nuclei_Intensity_MassDisplacement_CorrGFP']
''' + FOLD_AUTHORS + '''
fc8 = pd.DataFrame(fold_change)
'''),
        md('''
### Three-way figure and numbers

Bold: the two features of Fig 3C / 3D. Also listed: the value from the subsets' **own** files for
the features they kept (should be close to the published-list value; it differs only through
pyComBat, which runs on a different feature set).
'''),
        code('''
fig = tw.fold_change_figure(fc8, "AgNP fold change of the paper's 8 Fig 3B features (Fig 3B)", bold=list(tw.FIG3CD.values()))
fig.show()
table = fc8.rename(columns=LABELS).round(2)
for s in (SUBSET, PREDICTED):
    own = tw.read_agnp(s)
    own = own[(own.Metadata_Compound == "Non-treated") | ((own.Metadata_NPSize_nm == 100) & own.Metadata_Concentration_uM.isin([0.556, 1.111]))]
    med = own.groupby("Metadata_Compound")[[f for f in tw.PUB8 if f in own.columns]].median()
    table[f"{LABELS[s]}, own file"] = (med.loc["AgNP"] - med.loc["Non-treated"]).reindex(tw.PUB8).round(2)
table["same sign as Original (full)"] = [(np.sign(fc8.loc[f, [SUBSET, PREDICTED]]) == np.sign(fc8.loc[f, FULL])).sum() for f in fc8.index]
table.loc[fc8[FULL].sort_values(ascending=False).index]
'''),
        md('', id="sum-fc8"),
        md('''
## 2. Each series' own matching features (own files)

The features each series' own random forest ∩ Morpheus found (`three_way/checks/fig3B_matching_features.csv`),
the authors' cell unchanged. On Original (full) these are our re-selection (18 features), not the paper's 8.
'''),
        code('''
matching = pd.read_csv(tw.CHECKS / "fig3B_matching_features.csv")
fold_change = {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    myfile = str(tw.agnp_path(series))  # CellPaintMONO: path (each series' own file)
    df = pd.read_csv(myfile)
    cols_to_join = ["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"]
    df, new_col = feat_stat.col_generator(df, cols_to_join = cols_to_join)
    feats_to_plot = matching.loc[matching.series == series, "feature"].tolist()  # CellPaintMONO: the series' own matching features
''' + FOLD_AUTHORS + '''
own = pd.DataFrame(fold_change)
'''),
        code('''
sel_by = {f: "".join(k for s, k in zip(SERIES_ORDER, "FOM") if f in set(matching.loc[matching.series == s, "feature"])) for f in own.index}
order = own.mean(axis=1).sort_values().index.tolist()
fig = tw.fold_change_figure(own.rename(index=lambda f: f"{f} [{sel_by[f]}]"),
                            "Fold change of each series' own matching features",
                            bold=[f"{f} [{sel_by[f]}]" for f in tw.PUB8 if f in own.index],
                            order=[f"{f} [{sel_by[f]}]" for f in order],
                            note="No bar: not one of that series' matching features. Bold: one of the paper's 8.<br>"
                                 "[F/O/M] = matched in Original (full) / Original (subset) / MicroSplit (subset).")
fig.show()
'''),
        md('', id="sum-fcown"),
    ]


# ---------------------------------------------------------------------------------- Fig 3C/3D

def fig3cd_notebook():
    return [
        md('''
# cpg0039 — Fig 3C / 3D (two features per well across Ag100 doses), three-way

Our A3 notebook `Fig3CD_statistics.ipynb` (no deposited notebook makes 3C/3D) on three series: the
authors' helper `individual_feature_and_statistics/feat_stat.plot_and_stat`, unchanged (box per dose,
wells as points coloured by plate, statannotations stars; it picks Mann–Whitney or t-test by a
normality test on the whole column). Negative control = the 18 Non-treated wells; every dose has 9
wells, the same wells in all three series.

Fig 3C = `Cytoplasm_Texture_Entropy_CorrPI_20_03_256`, Fig 3D = `Nuclei_AreaShape_SpatialMoment_1_3`.
Neither subset kept either feature in its own feature selection, so the subsets are read from their
**published feature list** version. Published stars: 3C at 0.069, 0.139, 0.278, 0.556, 1.111 µM;
3D at 0.139, 0.278, 0.556, 1.111 µM (read from the figure). The paper's legend says t-test, its
Methods Mann–Whitney; both are listed. No randomness in this notebook.
'''),
        md(AGNP_SERIES_MD),
        md(PUBFEAT_MD),
        setup('''
import os, sys, tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, mannwhitneyu, normaltest

sys.path.append("original_notebooks")   # pristine copies of the authors' repositories
from scripts_notebooks_fossa.individual_feature_and_statistics import feat_stat
'''),
        md('## Feature-selection check (AgNP; details in `tSNE_3way.ipynb`)'),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)
pd.DataFrame({LABELS[s]: [f in tw.features(tw.read_agnp(s)) for f in tw.FIG3CD.values()] for s in SERIES_ORDER},
             index=list(tw.FIG3CD.values())).rename_axis("kept by the series' own selection?")
'''),
        md('## 1. The authors\' helper, per series'),
        code('''
order = tw.AG100_ORDER
pairs = [("Negative control", g) for g in order[1:]]
data, chosen = {}, {}
cwd = os.getcwd()
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    df = tw.agnp_groups(pd.read_csv(tw.agnp_path(series, variant="published_features")))
    data[series] = df
    print(LABELS[series], df.groupby("Metadata_Group").size().reindex(order).to_dict())
    for feature in tw.FIG3CD.values():
        display(Markdown(f"### {LABELS[series]}: {feature}"))
        chosen[(series, feature)] = "Mann-Whitney" if normaltest(df[feature].values).pvalue < 0.05 else "t-test"
        with tempfile.TemporaryDirectory() as tmp:  # plot_and_stat writes <feature>.svg; not kept
            os.chdir(tmp)
            try:
                feat_stat.plot_and_stat(df, feature, "Metadata_Group", "plasma", order_to_plot=order,
                                        hue_order_boxplot=order, pairs_stat=pairs, hue_col="Metadata_Group",
                                        new_labels=order, perform_stat_test=True, add_legend=False)
            finally:
                os.chdir(cwd)
'''),
        md('''
## 2. Tests, three-way

Each dose against the negative control of the same series: t-test (Fig 3 legend) and Mann–Whitney
(Methods) p values (not corrected for the 8 comparisons, as in the helper's output), and the difference
of medians. `helper's test` = the one `plot_and_stat` chose for that series and feature.
'''),
        code('''
rows = []
for s in SERIES_ORDER:
    df = data[s]
    for panel, feature in tw.FIG3CD.items():
        nc = df.loc[df.Metadata_Group == "Negative control", feature]
        for g in order[1:]:
            x = df.loc[df.Metadata_Group == g, feature]
            t, mw = ttest_ind(nc, x).pvalue, mannwhitneyu(nc, x, alternative="two-sided").pvalue
            rows.append({"panel": panel, "series": s, "dose": g, "helper's test": chosen[(s, feature)],
                         "t-test p": t, "Mann-Whitney p": mw, "median dose - median control": x.median() - nc.median(),
                         "significant": (mw if chosen[(s, feature)] == "Mann-Whitney" else t) < 0.05})
stats = pd.DataFrame(rows)
stats.to_csv(tw.CHECKS / "fig3CD_tests_3way.csv", index=False)
published = {"3C": ["0.069", "0.139", "0.278", "0.556", "1.111"], "3D": ["0.139", "0.278", "0.556", "1.111"]}
summary = []
for (panel, s), g in stats.groupby(["panel", "series"], sort=False):
    sig = [d.split()[1] for d in g.loc[g.significant, "dose"]]
    summary.append({"panel": panel, "series": LABELS[s], "test": g["helper's test"].iloc[0],
                    "significant doses (µM)": ", ".join(sig), "same as the paper": sig == published[panel],
                    "t-test significant doses": ", ".join(d.split()[1] for d in g.loc[g["t-test p"] < 0.05, "dose"])})
display(pd.DataFrame(summary))
stats.assign(series=stats.series.map(LABELS)).round(4)
'''),
        code('''
long = pd.concat([d.assign(series=s) for s, d in data.items()], ignore_index=True)
for panel, feature in tw.FIG3CD.items():
    st = stats[stats.panel == panel]
    tw.dose_box_figure(long, feature, st, f"Fig {panel}: {tw.readable(feature)} per well (* p < 0.05 vs negative control, star colour = series)").show()
'''),
        md('', id="sum-3cd"),
    ]


# ---------------------------------------------------------------------------------- Fig 4A UMAP

UMAP_AUTHORS_IMPORTS = '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import pycytominer
import os
import sys

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)

from umap import UMAP
from scripts_notebooks_fossa.pycombat_umap import combat_util
from combat.pycombat import pycombat
'''


def umap_notebook():
    return [
        md('''
# cpg0039 — Fig 4A (DILI UMAP), three-way

The authors' `livecellpainting/notebooks/Figure4_DILI/UMAP_Plots.ipynb`. The authors' cells run
unchanged on Original (full) (100 UMAP runs, cosine, 15 neighbours, min_dist 0.5; Orphenadrine 1 µM
and Lactose left out, Non-treated kept as in the 2025 revision). The two severity-coloured cells
(11, 15) are left out: they call `dili_score_color=True`, which no published version of the authors'
`combat_util` has (see `REPRODUCTION_CHECK.md`).

The subsets are then **placed into the Original (full) map** (decision D4): the authors' UMAP is
fitted on Original (full) and the subset wells are added with `transform`, so all series share one
map. For this the subsets use their **published feature list** version, and the map is fitted on
the published features both subsets use (446 of 456, deviation D-39-2). This notebook also carries the DILI **feature-selection check** and
the **cell counts** for all Fig 4 notebooks.
'''),
        md(DILI_SERIES_MD),
        md(PUBFEAT_MD),
        md(RANDOM_MD),
        setup(UMAP_AUTHORS_IMPORTS),
        md('''
## 1. Feature-selection check (DILI)

Each series ran the authors' feature selection (correlation, variance, blanks, outliers 500) on its
own joined table (Original (full): 5 plates; subsets: 3 plates); the rules are recomputed here with
the authors' pycytominer (0.2.0) on each series' table before selection (published for Original
(full)). For the subsets, `blank in a well (left out before pyComBat)` marks the features left out
because they were blank in a well (Original (subset): 11 vesicle-shape features, etoposide B9/B10 of 220607).
'''),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("dili")
'''),
        md('', id="sum-fs"),
        md('''
## 2. Cells per well (Fig 4 wells)

Original (full): cells per well from the authors' per-well backend files (2022 plates) and their
per-plate databases (2023 plates). Subsets: `Metadata_Object_Count` of our profiles. Subsets image
4 of 25 fields per well: as measured, and scaled to a whole well (× 25/4). First all plates, then
only the three 2022 plates (like with like).
'''),
        code('''
counts = tw.cell_counts("dili")
print("Original (full) fields per well: mean", round(counts.loc[counts.series == FULL, "fields"].mean(), 1),
      "min", counts.loc[counts.series == FULL, "fields"].min())
order = ["Non-treated", "Lactose"] + tw.DRUGS
display(Markdown("**All plates** (Original (full): 5 plates)"))
display(tw.cell_count_table(counts))
display(Markdown("**Only the three 2022 plates**"))
display(tw.cell_count_table(counts, plates=tw.DILI_PLATES_2022))
tw.cell_count_figure(counts, order, "Cells per well, Fig 4 wells of the three 2022 plates", plates=tw.DILI_PLATES_2022).show()
'''),
        md('', id="sum-cells"),
        md('## 3. The authors\' UMAP on Original (full)'),
        code('''
# myfile = eg.fileopenbox(msg="Choose a file", default=r"F:")
myfile = str(tw.dili_path(FULL))  # CellPaintMONO: path
print('Filename', myfile)
df = pd.read_csv(myfile)
n_neighbors_input = 15
min_dist_input = 0.5
metric = 'cosine'
hover_list = ['Metadata_Plate','Metadata_Well', 'Metadata_compound', 'Metadata_concentration_uM']
number_of_iterations=100
cols_to_join = ["Metadata_compound", "Metadata_concentration_uM"]
df, new_col = combat_util.col_generator(df, cols_to_join = cols_to_join)
filter_out=['Orphenadrine 1',
            # 'Non-treated 0',
            'Lactose 1', 'Lactose 10']
df_filtered = df.query(f'{new_col} not in {filter_out}').reset_index(drop=True)
print(len(df_filtered), "wells")
'''),
        code('''
plot_umap2 = combat_util.generate_x_y_umap(df_filtered, n_neighbors=n_neighbors_input, min_dist=min_dist_input, metric=metric, iterate=True, number_runs=number_of_iterations)

combat_util.plot_tsne(plot_umap2, color_col='Metadata_compound',
                    #   split_df = False, split_column = None, np = None,
                      hover_cols=hover_list,
                      size=True, size_col = "Metadata_concentration_uM",
                      x="0", y="1",
                      error_x="x_err", error_y="y_err",
                       dili_color=True
                      )
'''),
        code('''
## Paper revision 16/02/2025: add non-treated (Fig 4A)
df_3d = combat_util.generate_x_y_umap(df_filtered, n_neighbors=n_neighbors_input,
                                                  min_dist=min_dist_input, metric=metric, iterate=True,
                                                  number_runs=number_of_iterations, n_components=3)
df_3d["Metadata_concentration_uM_plot"] = df_3d["Metadata_concentration_uM"].replace(0, 5)
combat_util.plot_umap_3d(df_3d, color_col='Metadata_compound',
                    #   split_df = False, split_column = None, np = None,
                      hover_cols=hover_list,
                      size=True, size_col = "Metadata_concentration_uM_plot",
                      # x="0", y="1",
                      # error_x="x_err", error_y="y_err",
                       dili_color=True
                      )
'''),
        md('''
## 4. Subsets placed into the Original (full) map (D4)

The same wells are filtered in every series (Orphenadrine 1 µM and Lactose out, Non-treated in).
Every well is kept in both subsets. The map is fitted on Original (full) with the published
features both subsets use (446 of 456; the 10 left out are blank in a well or beyond ±500 in a subset,
deviation D-39-2, see the input table in `tSNE_3way`), so it differs slightly from the authors'
456-feature map shown above. Check printed below: largest difference between this map's Original
(full) coordinates and the authors' 100-run average.
'''),
        code('''
def filtered(series):
    d = tw.read_dili(series, variant="published_features") if series in (SUBSET, PREDICTED) else tw.read_dili(series)
    d, c = combat_util.col_generator(d, cols_to_join=["Metadata_compound", "Metadata_concentration_uM"])
    return d.query(f'{c} not in {filter_out}').reset_index(drop=True)

others = {s: filtered(s) for s in (SUBSET, PREDICTED)}
coords2 = tw.umap_place(df_filtered, others, n_components=2)
coords3 = tw.umap_place(df_filtered, others, n_components=3)
print("largest difference to the authors' 100-run map: 2D",
      np.abs(coords2.loc[coords2.series == FULL, ["0", "1"]].to_numpy() - plot_umap2[["0", "1"]].to_numpy()).max(),
      " 3D", np.abs(coords3.loc[coords3.series == FULL, ["0", "1", "2"]].to_numpy() - df_3d[["0", "1", "2"]].to_numpy()).max())
# Original (full), 3 plates: the same map coordinates, only the wells of the three 2022 plates
coords2 =pd.concat([coords2, coords2[(coords2.series == FULL) & coords2.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
coords3 = pd.concat([coords3, coords3[(coords3.series == FULL) & coords3.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
coords2.groupby("series").size()
'''),
        code('''
tw.umap_figure(coords2, tw.DILI_SERIES, "DILI wells in the Original (full) UMAP (2D); grey: all Original (full) wells").show()
tw.umap_figure(coords3, tw.DILI_SERIES, "Fig 4A map (3D UMAP), axes 1 and 2; grey: all Original (full) wells").show()
tw.umap3d_figure(coords3, [FULL, SUBSET, PREDICTED], "Fig 4A, three-way: subsets placed into the Original (full) 3D UMAP").show()
'''),
        md('''
### Numbers

* **same treatment as nearest well %**: share of a series' wells whose nearest other well of the same
  series is the same drug and dose (how well the map keeps treatments together; 13 treatments, chance
  about 8 %);
* **distance to same well**: for each subset well, the distance to the same plate and well of
  Original (full), as % of the typical distance between two Original (full) wells (median over wells).
'''),
        code('''
numbers = {2: tw.map_numbers(coords2, tw.DILI_SERIES), 3: tw.map_numbers(coords3, tw.DILI_SERIES)}
for k, t in numbers.items():
    display(Markdown(f"**{k}D map**"))
    display(t.assign(series=t.series.map(tw.LABELS_DILI)).round(1))
'''),
        md('''
### Seed spread

Fit on Original (full) and placement with UMAP seeds 0–9 (the authors' fixed seed is 0).
'''),
        code('''
rows = []
for seed in range(10):
    for k in (2, 3):
        c = tw.umap_place(df_filtered, others, n_components=k, seed=seed)
        c = pd.concat([c, c[(c.series == FULL) & c.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
        rows.append(tw.map_numbers(c, tw.DILI_SERIES).assign(seed=seed, dims=k))
spread = pd.concat(rows)
cols = ["same treatment as nearest well (%)", "distance to same well in Original (full) (% of typical distance)"]
for k in (2, 3):
    t = numbers[k].set_index("series")
    for col in cols:
        t[f"{col}, seeds 0–9"] = [tw.spread_text(spread.loc[(spread.dims == k) & (spread.series == s), col].round(1))
                                  if spread.loc[(spread.dims == k) & (spread.series == s), col].notna().any() else ""
                                  for s in t.index]
    display(Markdown(f"**{k}D map**"))
    display(t.rename(index=tw.LABELS_DILI).round(1))
'''),
        md('', id="sum-umap"),
    ]


# ---------------------------------------------------------------------------------- Fig 4B HDBSCAN

def hdbscan_notebook():
    return [
        md('''
# cpg0039 — Fig 4B (HDBSCAN on the DILI UMAP), three-way

The authors' `livecellpainting/notebooks/Figure4_DILI/HDBSCAN.ipynb`: 3D UMAP (50 runs, cosine, 15
neighbours, min_dist 0.5) of the drug wells (Orphenadrine 1 µM, Non-treated and Lactose left out),
then HDBSCAN (min_samples 6, min_cluster_size 10) and the agreement of the clusters with the drug
(adjusted Rand index ARI, adjusted mutual information AMI; 0 = no better than chance, 1 = clusters
are exactly the drugs); k-means (5 clusters) as an aside.

Two ways to bring in the subsets:
1. **placed into the Original (full) map** (decision D4, main): the authors' UMAP fitted on Original
   (full), subset wells (published feature list version) added with `transform`, then the authors'
   HDBSCAN on each series' wells;
2. **the authors' route on each series' own profiles** (own feature selection, own UMAP): what the
   authors' notebook gives when pointed at each series' file.

Original (full) on the three 2022 plates only is given both ways too (like with like).
Published (saved notebook output): ARI 0.229, AMI 0.388, 81.8 % of wells clustered; the paper's
text: orphenadrine and etoposide each form their own cluster, amiodarone and lovastatin share one.
'''),
        md(DILI_SERIES_MD),
        md(PUBFEAT_MD),
        md(RANDOM_MD),
        setup(UMAP_AUTHORS_IMPORTS + '''
import hdbscan
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from sklearn.decomposition import PCA
'''),
        md('## Feature-selection check (DILI; details in `UMAP_Plots_3way.ipynb`)'),
        code('fs_result, fs_dropped = tw.show_feature_selection("dili", details=False)'),
        md('## 1. The authors\' notebook on Original (full), 5 plates'),
        code('''
myfile = str(tw.dili_path(FULL))  # CellPaintMONO: path
print('Filename', myfile)
df = pd.read_csv(myfile)
n_neighbors_input = 15
min_dist_input = 0.5
metric = 'cosine'
hover_list = ['Metadata_Plate','Metadata_Well', 'Metadata_compound', 'Metadata_concentration_uM']
number_of_iterations=50
cols_to_join = ["Metadata_compound", "Metadata_concentration_uM"]
df, new_col = combat_util.col_generator(df, cols_to_join = cols_to_join)
filter_out=['Orphenadrine 1', 'Non-treated 0', 'Lactose 1', 'Lactose 10']
df_filtered = df.query(f'{new_col} not in {filter_out}').reset_index(drop=True)
meta = pycytominer.cyto_utils.features.infer_cp_features(df_filtered, metadata=True)
feat = [x for x in df_filtered.columns.tolist() if x not in meta]
X = pd.DataFrame(df_filtered, columns=feat)
y = pd.DataFrame(df_filtered, columns=meta)
df_3d = combat_util.generate_x_y_umap(df_filtered, n_neighbors=n_neighbors_input,
                                                  min_dist=min_dist_input, metric=metric, iterate=True,
                                                  number_runs=number_of_iterations, n_components=3)
selected_columns = df_3d[['0', '1', '2']]
result_array = selected_columns.to_numpy()
hdbscan_labels = hdbscan.HDBSCAN(min_samples=6, min_cluster_size=10, metric='euclidean').fit_predict(result_array)
df_3d["Metadata_hdbscan_label"] = hdbscan_labels
combat_util.plot_umap_3d(df_3d, color_col='Metadata_compound', hover_cols=hover_list,
                      size=True, size_col = "Metadata_concentration_uM", dili_color=True)
combat_util.plot_umap_3d(df_3d, color_col='Metadata_hdbscan_label', hover_cols=hover_list,
                      size=True, size_col = "Metadata_concentration_uM", discrete=True)
print((adjusted_rand_score(y['Metadata_compound'], hdbscan_labels), adjusted_mutual_info_score(y['Metadata_compound'], hdbscan_labels)))
clustered = (hdbscan_labels >= 0)
print((adjusted_rand_score(y['Metadata_compound'][clustered], hdbscan_labels[clustered]),
       adjusted_mutual_info_score(y['Metadata_compound'][clustered], hdbscan_labels[clustered])))
print(np.sum(clustered) / X.shape[0])
'''),
        md('''
## 2. Scores per series

`tw`-free helper below = the authors' scoring cells (HDBSCAN call, ARI/AMI on all wells and on the
clustered wells, % clustered, k-means with their settings), applied to each series' coordinates.
'''),
        code('''
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

def scores(coords, drugs):
    """The authors' cells 11-15 and 22-24 on one set of 3D coordinates."""
    result_array = coords[['0', '1', '2']].to_numpy()
    hdbscan_labels = hdbscan.HDBSCAN(min_samples=6, min_cluster_size=10, metric='euclidean').fit_predict(result_array)
    clustered = (hdbscan_labels >= 0)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=20, algorithm="elkan")
    kmeans_labels = kmeans.fit_predict(result_array)
    return hdbscan_labels, {
        "wells": len(drugs), "clusters": len(set(hdbscan_labels) - {-1}),
        "ARI": adjusted_rand_score(drugs, hdbscan_labels), "AMI": adjusted_mutual_info_score(drugs, hdbscan_labels),
        "ARI clustered": adjusted_rand_score(drugs[clustered], hdbscan_labels[clustered]),
        "AMI clustered": adjusted_mutual_info_score(drugs[clustered], hdbscan_labels[clustered]),
        "% clustered": 100 * np.sum(clustered) / len(drugs),
        "k-means ARI": adjusted_rand_score(drugs, kmeans_labels), "k-means NMI": normalized_mutual_info_score(drugs, kmeans_labels)}

def filtered(series, variant="own"):
    d = tw.read_dili(series, variant=variant)
    d, c = combat_util.col_generator(d, cols_to_join=["Metadata_compound", "Metadata_concentration_uM"])
    return d.query(f'{c} not in {filter_out}').reset_index(drop=True)
'''),
        md('''
### 2a. Placed into the Original (full) map (D4)

The map fitted once with seed 0 (= the authors' 50-run average, checked), subsets placed with
`transform`; Original (full), 3 plates = the 5-plate map's coordinates of the 2022 wells, clustered
on their own; also the 5-plate clusters scored on the 2022 wells only.
'''),
        code('''
others = {s: filtered(s, "published_features") for s in (SUBSET, PREDICTED)}
placed = tw.umap_place(df_filtered, others, n_components=3)
print("largest difference to the authors' 50-run map:",
      np.abs(placed.loc[placed.series == FULL, ["0", "1", "2"]].to_numpy() - df_3d[["0", "1", "2"]].to_numpy()).max())
placed = pd.concat([placed, placed[(placed.series == FULL) & placed.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
rows, labels_placed = [], {}
for s in tw.DILI_SERIES:
    c = placed[placed.series == s].reset_index(drop=True)
    lab, sc = scores(c, c["Metadata_compound"].to_numpy())
    labels_placed[s] = c.assign(cluster=lab)
    rows.append({"series": tw.LABELS_DILI[s], **sc})
full_on_2022 = labels_placed[FULL][labels_placed[FULL].Metadata_Plate.isin(tw.DILI_PLATES_2022)]
rows.append({"series": "Original (full), 5-plate clusters, 2022 wells only", "wells": len(full_on_2022),
             "ARI": adjusted_rand_score(full_on_2022.Metadata_compound, full_on_2022.cluster),
             "AMI": adjusted_mutual_info_score(full_on_2022.Metadata_compound, full_on_2022.cluster),
             "% clustered": 100 * (full_on_2022.cluster >= 0).mean()})
placed_scores = pd.DataFrame(rows)
placed_scores.round(3)
'''),
        code('''
# Which drugs share a cluster: wells per drug (rows) and HDBSCAN cluster (columns; -1 = not clustered)
for s in tw.DILI_SERIES:
    display(Markdown(f"**{tw.LABELS_DILI[s]}** (placed into the Original (full) map)"))
    display(pd.crosstab(labels_placed[s]["Metadata_compound"], labels_placed[s]["cluster"]))
'''),
        code('''
import plotly.graph_objects as go
from plotly.subplots import make_subplots
fig = make_subplots(rows=1, cols=4, subplot_titles=[tw.LABELS_DILI[s] for s in tw.DILI_SERIES], horizontal_spacing=0.04)
palette = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB", "#000000"]
for i, s in enumerate(tw.DILI_SERIES, start=1):
    d = labels_placed[s]
    for k, (cl, g) in enumerate(sorted(d.groupby("cluster"), key=lambda t: t[0])):
        fig.add_trace(go.Scatter(x=g["0"], y=g["1"], mode="markers", name=f"cluster {cl}" if cl >= 0 else "not clustered",
                                 legendgroup=str(cl), showlegend=False, hovertext=g["Metadata_compound"],
                                 marker=dict(size=3.5, color="rgb(200,200,200)" if cl < 0 else palette[cl % len(palette)],
                                             line=dict(color=tw.color(FULL if s == FULL3 else s), width=0.5))), row=1, col=i)
    fig.update_xaxes(showticklabels=False, row=1, col=i)
    fig.update_yaxes(showticklabels=False, row=1, col=i)
fig.update_layout(title="HDBSCAN clusters in the Original (full) 3D map",
                  width=tw.ns.mm(180), height=tw.ns.mm(62), margin=dict(l=tw.ns.mm(3), r=tw.ns.mm(2), t=tw.ns.mm(16), b=tw.ns.mm(4)))
fig = tw.ns.apply(fig)
for i, s in enumerate(tw.DILI_SERIES):
    fig.layout.annotations[i].font.color = tw.color(FULL if s == FULL3 else s)
tw.subtitle(fig, "Axes: UMAP 1 (x), UMAP 2 (y). Colour = cluster within each panel (numbers differ between panels), "
            "grey = not clustered; outline = series.", above_mm=7).show()
'''),
        md('''
### 2b. The authors' route on each series' own profiles

`generate_x_y_umap` (50 runs) + HDBSCAN on each series' own file (own feature selection; Original
(full), 3 plates = the published file's 2022 wells, map refitted on them). Each series has its own map,
so only the scores are compared.
'''),
        code('''
rows, labels_own = [], {}
for s in tw.DILI_SERIES:
    d = filtered(s)
    m = combat_util.generate_x_y_umap(d, n_neighbors=n_neighbors_input, min_dist=min_dist_input, metric=metric,
                                      iterate=True, number_runs=number_of_iterations, n_components=3)
    lab, sc = scores(m, d["Metadata_compound"].to_numpy())
    labels_own[s] = m.assign(cluster=lab)
    rows.append({"series": tw.LABELS_DILI[s], "features": len(tw.features(d)), **sc})
own_scores = pd.DataFrame(rows)
own_scores.round(3)
'''),
        code('''
for s in tw.DILI_SERIES:
    display(Markdown(f"**{tw.LABELS_DILI[s]}** (own map)"))
    display(pd.crosstab(labels_own[s]["Metadata_compound"], labels_own[s]["cluster"]))
'''),
        md('''
### Seed spread

Both routes with UMAP seeds 0–9 (one run per seed: the authors' 50 runs with one seed are the same
map). HDBSCAN itself has no randomness; k-means keeps the authors' seed 42.
'''),
        code('''
from umap import UMAP
rows = []
for seed in range(10):
    c = tw.umap_place(df_filtered, others, n_components=3, seed=seed)
    c = pd.concat([c, c[(c.series == FULL) & c.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
    for s in tw.DILI_SERIES:
        cs = c[c.series == s].reset_index(drop=True)
        rows.append({"route": "placed", "series": s, "seed": seed, **scores(cs, cs["Metadata_compound"].to_numpy())[1]})
        d = filtered(s)
        emb = UMAP(n_components=3, random_state=seed, **tw.UMAP_PARAMS).fit_transform(d[tw.features(d)])
        rows.append({"route": "own", "series": s, "seed": seed,
                     **scores(pd.DataFrame(emb, columns=["0", "1", "2"]), d["Metadata_compound"].to_numpy())[1]})
spread = pd.DataFrame(rows)
spread.to_csv(tw.CHECKS / "fig4B_seed_spread_3way.csv", index=False)
for route, table in [("placed", placed_scores), ("own", own_scores)]:
    t = table.set_index("series")[["ARI", "AMI", "% clustered"]].copy()
    for col in ["ARI", "AMI", "% clustered"]:
        t[f"{col}, seeds 0–9"] = ""
        for s in tw.DILI_SERIES:
            t.loc[tw.LABELS_DILI[s], f"{col}, seeds 0–9"] = tw.spread_text(
                spread.loc[(spread.route == route) & (spread.series == s), col].round(3))
    display(Markdown(f"**{'Placed into the Original (full) map' if route == 'placed' else 'Own profiles, own map'}**"))
    display(t.round(3))
'''),
        code('''
import plotly.graph_objects as go
fig = go.Figure()
for route, sym in [("placed", "circle"), ("own", "diamond")]:
    for s in tw.DILI_SERIES:
        v = spread[(spread.route == route) & (spread.series == s)]
        fig.add_trace(go.Box(y=v["ARI"], x=[f"{'placed in full map' if route == 'placed' else 'own map'}"] * len(v),
                             name=tw.LABELS_DILI[s], legendgroup=s, showlegend=route == "placed", offsetgroup=s,
                             marker=dict(color=tw.color(FULL if s == FULL3 else s), size=3, symbol=sym),
                             line=dict(color=tw.color(FULL if s == FULL3 else s), width=tw.ns.LINE_PT),
                             fillcolor=tw.FULL3_RGB if s == FULL3 else tw.color(s, 0.3), boxpoints="all", pointpos=0))
fig.update_layout(boxmode="group", title="HDBSCAN clusters vs drug (ARI), UMAP seeds 0–9",
                  margin=dict(l=tw.ns.mm(12), r=tw.ns.mm(2), t=tw.ns.mm(7), b=tw.ns.mm(22)))
fig.update_yaxes(title="Adjusted Rand index")
tw.ns.legend_below(fig, below_mm=10, height_mm=75)
fig.update_layout(width=tw.ns.mm(120), height=tw.ns.mm(75))
tw.ns.apply(fig).show()
'''),
        md('', id="sum-hdbscan"),
    ]


# ---------------------------------------------------------------------------------- RF iterations (4E RF half)

def rf_iterations_notebook():
    return [
        md('''
# cpg0039 — DILI random forest (deposited `random_forest_iterations.ipynb`), three-way

The authors' `scripts_notebooks_fossa/machine_learning/random_forest_iterations.ipynb`, run on each
series' own profiles (own feature selection): (1) all drugs against each other (Lactose,
Orphenadrine 1 µM and Non-treated out), (2) each drug (both doses; Orphenadrine 1 µM out) against
Lactose + Non-treated (`Metadata_control_type`), 100 iterations, 100 trees, depth 5, top 30 kept,
the 8f3e508 helper it was run with. This is the random-forest half of Fig 4E as deposited (top 30;
the Fig 4E percentages themselves are in `Fig4EF_feature_subgroups_3way`, top 100).
Outputs: `three_way/<series>/feature_importance/random_forest/DILI_compounds_vs_negcon.csv`.
'''),
        md(DILI_SERIES_MD),
        md(RANDOM_MD),
        setup(RF_AUTHORS_IMPORTS),
        md('## Feature-selection check (DILI; details in `UMAP_Plots_3way.ipynb`)'),
        code('fs_result, fs_dropped = tw.show_feature_selection("dili", details=False)'),
        md('## The authors\' cells, per series'),
        code('''
n_estimators_input=100
max_depth_input=5
number_iterations_input=100
tops = {}
for series in tw.DILI_SERIES:  # CellPaintMONO: loop over the series (incl. Original (full) on the three 2022 plates)
    display(Markdown(f"### {tw.LABELS_DILI[series]}"))
    df = tw.read_dili(series)  # CellPaintMONO: path (was a file picker)
    print(len(df), "wells")
    cols_to_join = ["Metadata_compound", "Metadata_concentration_uM"]
    df, new_col = random_forest_utils.col_generator(df, cols_to_join = cols_to_join)

    ## 2. Filter samples if needed
    list_filter_OUT=['Lactose 1','Lactose 10', 'Orphenadrine 1', 'Non-treated 0']
    df_filtered = df.query(f'{new_col} not in {list_filter_OUT}').reset_index(drop=True)

    ### All compounds against each other
    X, all_feature_importances, aggregate_feature_importances, model = random_forest_utils.random_forest_iterations(df_filtered,
                                                                        target = 'Metadata_compound',
                                                                        n_estimators=n_estimators_input,
                                                                        max_depth=max_depth_input,
                                                                        number_iterations=number_iterations_input
                                                                        )
    feat_importance_sd = np.std(all_feature_importances, axis=0)
    feature_ranking = np.argsort(aggregate_feature_importances)[::-1]
    features=[]
    importance=[]
    importance_sd=[]
    for i, feature_index in enumerate(feature_ranking):
            if i < 30:
                    features.append(X.columns[feature_index])
                    importance.append(aggregate_feature_importances[feature_index])
                    importance_sd.append(feat_importance_sd[feature_index])
    df_results = pd.DataFrame(list(zip(features, importance, importance_sd)), columns=['features', 'importance', 'importance_sd'])
    fig, ax = plt.subplots()
    df_results.sort_values(by=['importance'],ascending=True).plot.barh(x='features', y='importance', yerr='importance_sd', ax=ax,align="center")
    ax.set_title(f"Feature importances (100 iterations), {tw.LABELS_DILI[series]}")  # CellPaintMONO: series in the title
    ax.set_xlabel("Feature importance")
    fig.set_size_inches(18.5, 10.5)
    plt.show()
    tops[(series, "all drugs")] = df_results["features"].tolist()  # CellPaintMONO: keep the result

    ## Compounds against the negcon
    #### First, filter the Orphenadrine 1 because the mAP was below the threshold
    list_filter=['Orphenadrine 1']
    df_filtered = df.query(f'{new_col} not in {list_filter}').reset_index(drop=True)
    trt=['Aspirin', 'Amiodarone', 'Cyclophosphamide', 'Etoposide', 'Lovastatin', 'Orphenadrine']
    slice_to = ['Lactose', 'Non-treated']
    df_feats_list=[]
    with tw.quiet(prints=False):  # CellPaintMONO: display only; most_important_with_sd shows one 18 x 10 inch chart per drug
        for t in trt:
            slice_to.insert(0, t)
            print(slice_to)
            df_to_random = df_filtered.query(f'Metadata_compound in {slice_to}').reset_index(drop=True)

            X, all_feature_importances, aggregate_feature_importances, model = random_forest_utils.random_forest_iterations(df_to_random,
                                                                            target = 'Metadata_control_type',
                                                                            n_estimators=100,
                                                                            max_depth=5,
                                                                            number_iterations=100
                                                                            )

            df_temp = random_forest_utils.most_important_with_sd(X, all_feature_importances, aggregate_feature_importances, number_of_features_select=30, compound=t)

            df_feats_list.append(df_temp)

            slice_to = ['Lactose', 'Non-treated']
    df_feats = pd.concat(df_feats_list, axis='columns')
    for t in trt:  # CellPaintMONO: keep the result
        tops[(series, t)] = df_feats[f"{t}_features"].tolist()
    experiment="DILI_compounds_vs_negcon"
    output = str(tw.THREE_WAY / series / "feature_importance" / "random_forest")  # CellPaintMONO: path
    os.makedirs(output, exist_ok=True)  # CellPaintMONO: path
    filename = f"{experiment}.csv"
    out = os.path.join(output, filename)
    df_feats.to_csv(out, index=False)
'''),
        md('''
## Comparison: how many of the top-30 features two series share

Per comparison (drug vs Lactose + Non-treated; "all drugs" = drugs against each other). Original
(full), 3 plates is the like-with-like reference for the subsets.
'''),
        code('''
comparisons = ["all drugs"] + tw.DRUGS
pairs = [(FULL, FULL3), (FULL3, SUBSET), (FULL3, PREDICTED), (FULL, SUBSET), (FULL, PREDICTED), (SUBSET, PREDICTED)]
pair_name = lambda a, b: f"{tw.LABELS_DILI[a]} ∩ {tw.LABELS_DILI[b]}"
overlap = pd.DataFrame({pair_name(a, b): [len(set(tops[(a, c)]) & set(tops[(b, c)])) for c in comparisons] for a, b in pairs},
                       index=comparisons)
overlap
'''),
        md('''
### Seed spread

The same with the helper's seeds replaced by 0–9 (`tw.rf_seed`; one iteration per seed, which equals
100 iterations with that seed). Shown: shared top-30 features with Original (full), 3 plates, min–max over seeds.
'''),
        code('''
rows = []
with tw.quiet():
    for s in tw.DILI_SERIES:
        df, new_col = random_forest_utils.col_generator(tw.read_dili(s), cols_to_join=["Metadata_compound", "Metadata_concentration_uM"])
        df = df.query(f"{new_col} not in ['Orphenadrine 1']").reset_index(drop=True)
        for drug in tw.DRUGS:
            d = df.query(f"Metadata_compound in {[drug, 'Lactose', 'Non-treated']}").reset_index(drop=True)
            for seed in range(10):
                with tw.rf_seed(random_forest_utils, seed):
                    X_, _, agg, _ = random_forest_utils.random_forest_iterations(d, target='Metadata_control_type', n_estimators=100, max_depth=5, number_iterations=1)
                rows.append({"series": s, "drug": drug, "seed": seed, "top": set(X_.columns[i] for i in np.argsort(agg)[::-1][:30])})
seeds = pd.DataFrame(rows).set_index(["series", "drug", "seed"])["top"]
t = {}
for s in [FULL, SUBSET, PREDICTED]:
    t[f"{tw.LABELS_DILI[s]} ∩ {tw.LABELS_DILI[FULL3]}"] = [
        tw.spread_text([len(seeds[(s, drug, k)] & seeds[(FULL3, drug, k)]) for k in range(10)]) for drug in tw.DRUGS]
pd.DataFrame(t, index=tw.DRUGS)
'''),
        md('', id="sum-rfit"),
    ]


# ---------------------------------------------------------------------------------- Fig 4E/4F

def fig4ef_notebook():
    return [
        md('''
# cpg0039 — Fig 4E / 4F (feature groups of the random forest ∩ Morpheus features), three-way

Our A3 notebook `Fig4EF_feature_subgroups.ipynb` (no deposited notebook makes 4E/4F) on each
series' own profiles. Per DILI drug (both doses; Orphenadrine 1 µM out) vs Lactose + Non-treated:
random forest (the authors' HEAD `random_forest_iterations`, 100 iterations, 100 trees, depth 5,
top 100), Morpheus marker selection (T-Test, 50 per direction = 100), matching = in both lists;
shares per feature group with the authors' `feat_importance_plot` functions; 4F splits the
matching features of etoposide and orphenadrine by the sign of (median treated − median controls).
On Original (full) these settings (HEAD helper, top 100, Morpheus 50 + 50) reproduce the published
4E exactly for amiodarone and etoposide and within 1–6 points for the other drugs (`REPRODUCTION_CHECK.md`).

Paper values (read from Fig 4E / 4F) are shown as open diamonds; they come from all 5 plates.
'''),
        md(DILI_SERIES_MD),
        md(RANDOM_MD),
        setup('''
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pycytominer

sys.path.append("original_notebooks")   # pristine copies of the authors' repositories
from scripts_notebooks_fossa.machine_learning import random_forest_utils as rf_head
from scripts_notebooks_fossa.machine_learning import feat_importance_plot as FIP
'''),
        md('## Feature-selection check (DILI; details in `UMAP_Plots_3way.ipynb`)'),
        code('fs_result, fs_dropped = tw.show_feature_selection("dili", details=False)'),
        md('''
## 1. Selection per drug and series

The authors' HEAD helper shows a top-50 bar chart and prints its accuracies on every call; the
charts are switched off here (24 calls; display only) and the accuracies kept.
'''),
        code('''
GROUPS = ["Intensity", "Texture", "Granularity", "RadialDistribution", "Correlation", "AreaShape"]
COMPARTMENTS = ["Cells", "Cytoplasm", "Nuclei"]
CHANNELS = ["CorrGFP", "CorrPI"]
DRUGS = ['Aspirin', 'Amiodarone', 'Cyclophosphamide', 'Etoposide', 'Lovastatin', 'Orphenadrine']

def subgroup_percent(features):
    _, per_group, _ = FIP.feats_per_compartment_per_group_per_channel(COMPARTMENTS, features, GROUPS, CHANNELS)
    _, pct = FIP.count_list_of_sublists(per_group, len(features))
    return dict(zip(GROUPS, pct))

def channel_percent(features):
    _, _, per_channel = FIP.feats_per_compartment_per_group_per_channel(COMPARTMENTS, features, GROUPS, CHANNELS)
    return {c: 100 * len(l) / len(features) for c, l in zip(CHANNELS, per_channel)}

def drug_table(series):
    data = tw.read_dili(series)
    return data[~((data.Metadata_compound == "Orphenadrine") & (data.Metadata_concentration_uM == 1))].reset_index(drop=True)

rows, matches, fold, morph_sets, ties = [], {}, {}, {}, []
for sname in tw.DILI_SERIES:  # CellPaintMONO: loop over the series
    data = drug_table(sname)
    for drug in DRUGS:
        d = data.query(f"Metadata_compound in {[drug, 'Lactose', 'Non-treated']}").reset_index(drop=True)
        feats = pycytominer.cyto_utils.features.infer_cp_features(d, metadata=False)
        m = tw.morpheus(d, feats, "Metadata_control_type", "trt", "negcon", 50)
        morph = set(m.loc[m.selected == 1, "feature"])
        morph_sets[(sname, drug)] = morph
        print(tw.LABELS_DILI[sname], drug, end=": ")
        with tw.quiet(prints=False):
            res, _, _ = rf_head.random_forest_iterations(d, target='Metadata_control_type', n_estimators=100,
                                                         max_depth=5, number_iterations=100)
        rf = res["features"].head(100).tolist()
        # CellPaintMONO: ties at the top-100 cut (the helper ranks equal importances by column order)
        imp = res["importance"].to_numpy()
        cut = np.sort(imp)[::-1][min(99, len(imp) - 1)]
        ties.append({"series": tw.LABELS_DILI[sname], "drug": drug, "features with importance > 0": int((imp > 0).sum()),
                     "importance at rank 100": round(float(cut), 6),
                     "features tied at that value": int(np.isclose(imp, cut, rtol=0, atol=1e-12).sum())})
        med = d.groupby("Metadata_control_type")[feats].median()
        fold[(sname, drug)] = med.loc["trt"] - med.loc["negcon"]
        match = sorted(set(rf) & morph)
        matches[(sname, drug)] = match
        rows.append({"series": sname, "drug": drug, "wells": len(d), "n_matching": len(match),
                     **subgroup_percent(match), **{f"% {c}": p for c, p in channel_percent(match).items()}})
pct = pd.DataFrame(rows)
pct.to_csv(tw.CHECKS / "fig4E_subgroup_percent_3way.csv", index=False)
pd.DataFrame([{"series": s, "drug": d, "feature": f} for (s, d), l in matches.items() for f in l]
            ).to_csv(tw.CHECKS / "fig4E_matching_features_3way.csv", index=False)
'''),
        md('''
### Ties at the "top 100" cut

The random forest gives many features exactly the same importance (often 0). The authors' helper
orders equal importances by their column position, so when the 100th place falls inside a tie,
which features enter the "top 100" depends on column order, which differs between series. Per
series and drug: how many features have any importance at all, the importance at rank 100 and how
many features share it. Only features also chosen by Morpheus count as "matching", so few
zero-importance features end up in the 4E/4F lists, but the cut itself is arbitrary inside a tie.
'''),
        code('''
pd.DataFrame(ties).pivot(index="drug", columns="series").reindex(DRUGS)
'''),
        md('''
### How many matching features the series share

Shared matching features (in both lists) out of all matching features of the pair (union), per
drug. The percentages per feature group (Fig 4E) can agree while the features behind them differ.
'''),
        code('''
pairs = [(SUBSET, PREDICTED), (FULL3, SUBSET), (FULL3, PREDICTED), (FULL, FULL3)]
pd.DataFrame({f"{tw.LABELS_DILI[a]} ∩ {tw.LABELS_DILI[b]}": [
    f"{len(set(matches[(a, d)]) & set(matches[(b, d)]))} of {len(set(matches[(a, d)]) | set(matches[(b, d)]))}" for d in DRUGS]
    for a, b in pairs}, index=DRUGS)
'''),
        md('## 2. Fig 4E, three-way'),
        code('''
PUB_4E = pd.DataFrame({  # read from published Fig 4E (percent, rounded; '-' = 0)
    "Aspirin":          [12, 38, 12, 10, 4, 23],
    "Amiodarone":       [22, 54, 2, 8, 0, 14],
    "Cyclophosphamide": [21, 49, 9, 4, 2, 15],
    "Etoposide":        [11, 33, 27, 0, 0, 29],
    "Lovastatin":       [12, 52, 14, 14, 2, 6],
    "Orphenadrine":     [20, 38, 12, 8, 10, 12]}, index=GROUPS).T
tw.subgroup_figure(pct, "Fig 4E: % of the matching features in each feature group (◇ paper, 5 plates)", DRUGS, published=PUB_4E).show()
wide = pct.assign(series=pct.series.map(tw.LABELS_DILI)).set_index(["drug", "series"])[["n_matching"] + GROUPS + ["% CorrPI"]].round(0)
wide
'''),
        code('''
# Largest difference (percentage points over the six groups) from Original (full), 3 plates, and from the paper
rows = []
for drug in DRUGS:
    ref3 = pct[(pct.series == FULL3) & (pct.drug == drug)][GROUPS].iloc[0]
    for s in tw.DILI_SERIES:
        v = pct[(pct.series == s) & (pct.drug == drug)][GROUPS].iloc[0]
        rows.append({"drug": drug, "series": tw.LABELS_DILI[s],
                     "max |diff| vs Original (full), 3 plates": (v - ref3).abs().max().round(1),
                     "max |diff| vs paper": (v.round(0) - PUB_4E.loc[drug]).abs().max(),
                     "matching shared with Original (full), 3 plates": len(set(matches[(s, drug)]) & set(matches[(FULL3, drug)]))})
diff4e = pd.DataFrame(rows)
diff4e.pivot(index="drug", columns="series")
'''),
        md('', id="sum-4e"),
        md('## 3. Fig 4F (etoposide and orphenadrine: increased vs decreased features)'),
        code('''
PUB_4F = {("Etoposide", "increased"): {"Intensity": 24, "Texture": 57, "Granularity": 10, "AreaShape": 10},
          ("Etoposide", "decreased"): {"Texture": 12, "Granularity": 42, "AreaShape": 46},
          ("Orphenadrine", "increased"): {"Intensity": 16, "Texture": 40, "Granularity": 20, "RadialDistribution": 8, "Correlation": 4, "AreaShape": 12},
          ("Orphenadrine", "decreased"): {"Intensity": 24, "Texture": 36, "Granularity": 4, "RadialDistribution": 8, "Correlation": 16, "AreaShape": 12}}
rows = []
for (s, drug), match in matches.items():
    if drug not in ("Etoposide", "Orphenadrine"):
        continue
    fc = fold[(s, drug)].reindex(match)
    for direction, lst in [("increased", fc[fc > 0].index.tolist()), ("decreased", fc[fc < 0].index.tolist())]:
        ours = subgroup_percent(lst) if lst else {g: 0 for g in GROUPS}
        rows.append({"series": s, "panel": f"{drug}, {direction}", "n": len(lst), **ours})
f4f = pd.DataFrame(rows)
pub4f = pd.DataFrame({f"{d}, {k}": {g: v.get(g, 0) for g in GROUPS} for (d, k), v in PUB_4F.items()}).T
panels = ["Etoposide, increased", "Etoposide, decreased", "Orphenadrine, increased", "Orphenadrine, decreased"]
tw.subgroup_figure(f4f, "Fig 4F: feature groups of the increased / decreased matching features (◇ paper)", panels,
                   panel_col="panel", published=pub4f).show()
f4f.assign(series=f4f.series.map(tw.LABELS_DILI)).set_index(["panel", "series"]).round(0)
'''),
        md('', id="sum-4f"),
        md('''
## 4. Supp. S12 numbers

Text: AO-Red (CorrPI) share of the matching features 52 % (amiodarone), 90 % (lovastatin);
amiodarone and lovastatin share 30 % of their features.
'''),
        code('''
rows = []
for s in tw.DILI_SERIES:
    g = pct[pct.series == s].set_index("drug")
    a, l = set(matches[(s, "Amiodarone")]), set(matches[(s, "Lovastatin")])
    rows.append({"series": tw.LABELS_DILI[s], "% AO-Red amiodarone (paper 52)": round(g.loc["Amiodarone", "% CorrPI"], 1),
                 "% AO-Red lovastatin (paper 90)": round(g.loc["Lovastatin", "% CorrPI"], 1),
                 "amiodarone ∩ lovastatin, % of amiodarone's (paper 30)": round(100 * len(a & l) / max(len(a), 1), 1)})
s12 = pd.DataFrame(rows)
s12
'''),
        md('''
## 5. Seed spread

The random forest with seeds 0–9 (`tw.rf_seed`; one iteration per seed = 100 iterations with that
seed), Morpheus unchanged. Shown per drug: number of matching features and the Texture share (the
largest group), min–max over seeds.
'''),
        code('''
rows = []
with tw.quiet():
    for s in tw.DILI_SERIES:
        data = drug_table(s)
        for drug in DRUGS:
            d = data.query(f"Metadata_compound in {[drug, 'Lactose', 'Non-treated']}").reset_index(drop=True)
            for seed in range(10):
                with tw.rf_seed(rf_head, seed):
                    res, _, _ = rf_head.random_forest_iterations(d, target='Metadata_control_type', n_estimators=100,
                                                                 max_depth=5, number_iterations=1)
                match = sorted(set(res["features"].head(100)) & morph_sets[(s, drug)])
                rows.append({"series": s, "drug": drug, "seed": seed, "n": len(match), **subgroup_percent(match)})
spread = pd.DataFrame(rows)
spread.to_csv(tw.CHECKS / "fig4E_seed_spread_3way.csv", index=False)
out = {}
for s in tw.DILI_SERIES:
    for col, name in [("n", "matching"), ("Texture", "% Texture")]:
        out[(tw.LABELS_DILI[s], name)] = [tw.spread_text(spread.loc[(spread.series == s) & (spread.drug == d), col].round(0)) for d in DRUGS]
pd.DataFrame(out, index=DRUGS)
'''),
        md('', id="sum-seed"),
    ]


# ================================================================================== own-feature versions
# The figures whose main notebook reads the subsets' published-feature-list version, redone with
# every series on its own feature selection.

OWN_MD = '''
**Own feature selection.** Here every series is read from its own file: the features its own run of the
authors' feature selection kept (AgNP 339 / 413 / 431, DILI 456 / 481 / 497). The main notebook
(`{main}`) reads the subsets' **published feature list** version instead; that version is kept
unchanged and its numbers are repeated below for comparison ("published list").
'''

AGNP_RC = '''
SMALL_SIZE = 10
MEDIUM_SIZE = 12
BIGGER_SIZE = 14
BB = 18
BBB=20

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=MEDIUM_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=BBB)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=BBB)    # fontsize of the tick labels
plt.rc('ytick', labelsize=BBB)    # fontsize of the tick labels
plt.rc('legend', fontsize=BIGGER_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

# Load the font from file and set it as the default for text elements
plt.rcParams['font.sans-serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.serif'] = ['Open Sans', 'Arial', 'sans-serif']
plt.rcParams['font.monospace'] = ['Open Sans', 'Arial', 'sans-serif']

color_bars = '#CFFFFF'
'''

STAND_IN_MD = '''
**Stand-ins.** When a series' own selection removed a feature, we name the feature its own selection
kept that is most correlated with it (Pearson r over the series' wells before selection, the table the
"near-copy" rule saw). r can be negative (e.g. texture Entropy vs InverseDifferenceMoment): then the
stand-in moves the opposite way. A stand-in is a different measurement, so its numbers are not the
paper's feature; they show what the series' own feature list offers instead.
'''


def fold_own_notebook():
    return [
        md('''
# cpg0039 — Fig 3B bars (AgNP fold change), three-way, own feature selection

The authors' `Fold_change.ipynb` cell (median of the Ag100 0.556 + 1.111 µM wells minus median of the
Non-treated wells) on each series' **own** file. The paper's 8 features are typed into the authors'
notebook; each subset's own selection removed most of them, so this notebook says which, why, and
what the series' own features give instead:
1. the paper's 8: own value where the series kept the feature, otherwise its stand-in;
2. each series' own top features (its own random forest ∩ Morpheus matching features).
'''),
        md(AGNP_SERIES_MD),
        md(OWN_MD.format(main="Fold_change_3way.ipynb")),
        md(STAND_IN_MD),
        setup('''
import pandas as pd
import numpy as np
import plotly.express as px
import pycytominer
import seaborn as sns
import matplotlib.pyplot as plt

import sys

sys.path.append("original_notebooks")  # CellPaintMONO: path (pristine copies of the authors' repositories)
from scripts_notebooks_fossa.individual_feature_and_statistics import feat_stat
'''),
        md('## Feature-selection check (AgNP; details in `tSNE_3way.ipynb`)'),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)
si = tw.own_stand_ins("agnp", tw.PUB8)
display(Markdown("**The paper's 8 Fig 3B features in each series' own selection**"))
display(si.assign(series=si.series.map(LABELS), feature=si.feature.map(tw.readable),
                  stand_in=si.stand_in.map(lambda f: tw.readable(f) if isinstance(f, str) else f)).round(3))
si.groupby("series", sort=False)["kept"].sum().rename(index=LABELS).rename("paper's 8 kept by own selection")
'''),
        code(AGNP_RC),
        md('## 1. The paper\'s 8 features, own files (stand-ins where removed)'),
        code('''
fold_change = {}
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    display(Markdown(f"### {LABELS[series]}"))
    myfile = str(tw.agnp_path(series))  # CellPaintMONO: path (each series' own file)
    print('Filename', myfile)
    df = pd.read_csv(myfile)
    cols_to_join = ["Metadata_Compound", "Metadata_NPSize_nm", "Metadata_Concentration_uM"]
    df, new_col = feat_stat.col_generator(df, cols_to_join = cols_to_join)
    # CellPaintMONO: the paper's 8, or the series' stand-in where its own selection removed one
    feats_to_plot = list(dict.fromkeys(si.loc[si.series == series, "stand_in"]))
''' + FOLD_AUTHORS + '''
'''),
        code('''
# Published-list values (as in Fold_change_3way.ipynb) for the comparison
def fold(df, feats):
    d = df[(df.Metadata_Compound == "Non-treated") | ((df.Metadata_NPSize_nm == 100) & df.Metadata_Concentration_uM.isin([0.556, 1.111]))]
    med = d.groupby("Metadata_Compound")[feats].median()
    return med.loc["AgNP"] - med.loc["Non-treated"]

published = {s: fold(tw.read_agnp(s, variant="published_features"), tw.PUB8) for s in (SUBSET, PREDICTED)}
rows = []
for f in tw.PUB8:
    row = {"paper's feature": tw.readable(f), "Original (full)": fold_change[FULL][f]}
    for s in (SUBSET, PREDICTED):
        x = si[(si.series == s) & (si.feature == f)].iloc[0]
        row[f"{LABELS[s]}, published list"] = published[s][f]
        row[f"{LABELS[s]}, own"] = fold_change[s][x.stand_in]
        row[f"{LABELS[s]}, own feature"] = "same feature" if x.kept else f"stand-in {tw.readable(x.stand_in)} (r = {x.r:.2f})"
    rows.append(row)
compare8 = pd.DataFrame(rows).set_index("paper's feature")
compare8.round(2)
'''),
        code('''
# Figure: own value of the feature, or of its stand-in turned by the sign of r (so it points the way
# the paper's feature would); hatched = stand-in
own8 = pd.DataFrame({FULL: fold_change[FULL][tw.PUB8]})
for s in (SUBSET, PREDICTED):
    x = si[si.series == s].set_index("feature")
    own8[s] = [fold_change[s][x.loc[f, "stand_in"]] * np.sign(x.loc[f, "r"]) for f in tw.PUB8]
fig = tw.fold_change_figure(own8, "Paper's 8 Fig 3B features, own feature selection", bold=list(tw.FIG3CD.values()),
                            note="Subsets: the feature where their own selection kept it, else its most correlated kept feature<br>"
                                 "(sign turned when r < 0). Kept: Original (subset) 2 of 8, MicroSplit (subset) 1 of 8.")
for s in (SUBSET, PREDICTED):  # hatch the stand-in bars
    kept = si[si.series == s].set_index("feature")["kept"]
    tr = [t for t in fig.data if t.name == LABELS[s]][0]
    order = [f for f in own8[FULL].sort_values().index]
    tr.marker.pattern = dict(shape=["" if kept[f] else "/" for f in order], size=3, solidity=0.3)
fig.show()
'''),
        md('', id="sum-fc8own"),
        md('''
## 2. Each series' own top features

Each series' own matching features (random forest top 30 ∩ Morpheus 15 + 15, from
`Compare_RandomForest_Morpheus_3way.ipynb`; `three_way/checks/fig3B_matching_features.csv`), from its
own file; the 8 with the largest fold change (either direction) are listed, the counterpart of the
paper's 8.
'''),
        code('''
matching = pd.read_csv(tw.CHECKS / "fig3B_matching_features.csv")
rows = []
for s in SERIES_ORDER:
    feats = matching.loc[matching.series == s, "feature"].tolist()
    fc = fold(tw.read_agnp(s), feats)
    top = fc.reindex(fc.abs().sort_values(ascending=False).index).head(8)
    for rank, (f, v) in enumerate(top.items(), start=1):
        rows.append({"series": LABELS[s], "rank": rank, "feature": tw.readable(f), "fold change": round(v, 2),
                     "one of the paper's 8": f in tw.PUB8,
                     "matching in Original (full) too": f in set(matching.loc[matching.series == FULL, "feature"])})
own_top = pd.DataFrame(rows)
display(own_top.groupby("series", sort=False).agg(matching=("feature", "size"),
        paper8=("one of the paper's 8", "sum"), shared_with_full=("matching in Original (full) too", "sum")))
own_top
'''),
        md('', id="sum-fctop"),
        md('## 3. Key numbers in three versions'),
        code('''
key = pd.DataFrame({
    "Original (full)": [8, 8, fold_change[FULL][tw.FIG3CD["3C"]], fold_change[FULL][tw.FIG3CD["3D"]]],
    **{f"{LABELS[s]}, published list": [8, int((np.sign(published[s]) == np.sign(fold_change[FULL][tw.PUB8])).sum()),
                                         published[s][tw.FIG3CD["3C"]], published[s][tw.FIG3CD["3D"]]] for s in (SUBSET, PREDICTED)},
    **{f"{LABELS[s]}, own": [int(si[si.series == s].kept.sum()), int((np.sign(own8[s]) == np.sign(own8[FULL])).sum()),
                             own8[s][tw.FIG3CD["3C"]], own8[s][tw.FIG3CD["3D"]]] for s in (SUBSET, PREDICTED)}},
    index=["paper's 8 available", "paper's 8 with the same sign as Original (full)",
           "fold change, 3C feature (own: stand-in, sign-turned)", "fold change, 3D feature (own: stand-in, sign-turned)"])
key.round(2)
'''),
        md('', id="sum-fckey"),
    ]


def fig3cd_own_notebook():
    return [
        md('''
# cpg0039 — Fig 3C / 3D, three-way, own feature selection

Fig 3C = `Cytoplasm_Texture_Entropy_CorrPI_20_03_256`, Fig 3D = `Nuclei_AreaShape_SpatialMoment_1_3`.
The authors' route reads these features from the feature-selected, pyComBat-corrected file (the same
file as every Fig 3 panel; no deposited notebook makes 3C/3D, our A3 notebook uses that file). Neither
subset's own selection kept either feature, so **in the subsets' own files both features are absent**;
reading them from the profiles before selection would not be the authors' route, so it is not done here.

Instead the authors' helper `feat_stat.plot_and_stat` (unchanged) and the same tests as the main notebook
are run on each subset's **stand-in**: the feature its own selection kept that is most correlated with the
paper's feature. Original (full) uses the paper's feature itself.
'''),
        md(AGNP_SERIES_MD),
        md(OWN_MD.format(main="Fig3CD_statistics_3way.ipynb")),
        md(STAND_IN_MD),
        setup('''
import os, sys, tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, mannwhitneyu, normaltest

sys.path.append("original_notebooks")   # pristine copies of the authors' repositories
from scripts_notebooks_fossa.individual_feature_and_statistics import feat_stat
'''),
        md('## Feature-selection check (AgNP; details in `tSNE_3way.ipynb`)'),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("agnp", details=False)
si = tw.own_stand_ins("agnp", list(tw.FIG3CD.values()))
panel_of = {f: p for p, f in tw.FIG3CD.items()}
si.assign(panel=si.feature.map(panel_of), series=si.series.map(LABELS), feature=si.feature.map(tw.readable),
          stand_in=si.stand_in.map(tw.readable)).set_index(["panel", "series"]).round(3)
'''),
        md('## 1. The authors\' helper on each series\' own file (stand-ins for the subsets)'),
        code('''
order = tw.AG100_ORDER
pairs = [("Negative control", g) for g in order[1:]]
data, chosen, used = {}, {}, {}
cwd = os.getcwd()
for series in SERIES_ORDER:  # CellPaintMONO: loop over the three series
    df = tw.agnp_groups(pd.read_csv(tw.agnp_path(series)))  # CellPaintMONO: each series' own file
    data[series] = df
    for panel, paper_feature in tw.FIG3CD.items():
        feature = si[(si.series == series) & (si.feature == paper_feature)].stand_in.iloc[0]  # CellPaintMONO: stand-in
        used[(series, panel)] = feature
        display(Markdown(f"### {LABELS[series]}, Fig {panel}: {feature}"))
        chosen[(series, panel)] = "Mann-Whitney" if normaltest(df[feature].values).pvalue < 0.05 else "t-test"
        with tempfile.TemporaryDirectory() as tmp:  # plot_and_stat writes <feature>.svg; not kept
            os.chdir(tmp)
            try:
                feat_stat.plot_and_stat(df, feature, "Metadata_Group", "plasma", order_to_plot=order,
                                        hue_order_boxplot=order, pairs_stat=pairs, hue_col="Metadata_Group",
                                        new_labels=order, perform_stat_test=True, add_legend=False)
            finally:
                os.chdir(cwd)
'''),
        md('''
## 2. Tests, and the key number in three versions

Same tests as `Fig3CD_statistics_3way.ipynb` (each dose vs the negative control of the same series;
`significant` uses the test the helper chose). The published-list rows are read from that notebook's
output (`three_way/checks/fig3CD_tests_3way.csv`).
'''),
        code('''
rows = []
for s in SERIES_ORDER:
    df = data[s]
    for panel in tw.FIG3CD:
        feature = used[(s, panel)]
        nc = df.loc[df.Metadata_Group == "Negative control", feature]
        for g in order[1:]:
            x = df.loc[df.Metadata_Group == g, feature]
            t, mw = ttest_ind(nc, x).pvalue, mannwhitneyu(nc, x, alternative="two-sided").pvalue
            rows.append({"panel": panel, "series": s, "feature": feature, "dose": g, "helper's test": chosen[(s, panel)],
                         "t-test p": t, "Mann-Whitney p": mw, "median dose - median control": x.median() - nc.median(),
                         "significant": (mw if chosen[(s, panel)] == "Mann-Whitney" else t) < 0.05})
stats = pd.DataFrame(rows)
stats.to_csv(tw.CHECKS / "fig3CD_tests_3way_own_features.csv", index=False)
pub = pd.read_csv(tw.CHECKS / "fig3CD_tests_3way.csv")
published = {"3C": ["0.069", "0.139", "0.278", "0.556", "1.111"], "3D": ["0.139", "0.278", "0.556", "1.111"]}

def doses(g, col="significant"):
    sig = [d.split()[1] for d in g.loc[g[col] if col == "significant" else g[col] < 0.05, "dose"]]
    return ", ".join(sig)

rows = []
for panel in tw.FIG3CD:
    rows.append({"panel": panel, "version": "paper (figure)", "feature": tw.FIG3CD[panel], "significant doses (µM)": ", ".join(published[panel])})
    for s in SERIES_ORDER:
        for version, table in ([("own", stats)] if s == FULL else [("published list", pub), ("own", stats)]):
            g = table[(table.panel == panel) & (table.series == s)]
            name = LABELS[s] + ("" if s == FULL else f", {version}")
            rows.append({"panel": panel, "version": name,
                         "feature": tw.FIG3CD[panel] if version == "published list" else used[(s, panel)],
                         "test": g["helper's test"].iloc[0], "significant doses (µM)": doses(g),
                         "n significant": int(g.significant.sum()), "t-test significant doses": doses(g, "t-test p"),
                         "same direction as Original (full) at 1.111 µM": None})
key = pd.DataFrame(rows)
# direction at the top dose, stand-in turned by the sign of its r
top = {}
for s in SERIES_ORDER:
    for panel in tw.FIG3CD:
        r = si[(si.series == s) & (si.feature == tw.FIG3CD[panel])].r.iloc[0]
        top[(s, panel, "own")] = np.sign(r) * stats[(stats.series == s) & (stats.panel == panel) & (stats.dose == order[-1])]["median dose - median control"].iloc[0]
        top[(s, panel, "published list")] = pub[(pub.series == s) & (pub.panel == panel) & (pub.dose == order[-1])]["median dose - median control"].iloc[0]
for i, row in key.iterrows():
    if row.version.startswith("paper"):
        continue
    s = next(x for x in SERIES_ORDER if row.version.startswith(LABELS[x]))
    v = "published list" if row.version.endswith("published list") else "own"
    key.loc[i, "same direction as Original (full) at 1.111 µM"] = bool(np.sign(top[(s, row.panel, v)]) == np.sign(top[(FULL, row.panel, "own")]))
key.assign(feature=key.feature.map(tw.readable))
'''),
        code('''
for panel in tw.FIG3CD:
    long = pd.concat([data[s][["Metadata_Group", used[(s, panel)]]].rename(columns={used[(s, panel)]: "value"}).assign(series=s)
                      for s in SERIES_ORDER], ignore_index=True)
    st = stats[stats.panel == panel]
    fig = tw.dose_box_figure(long, "value", st, f"Fig {panel}, own feature selection (* p < 0.05 vs negative control)")
    r = {s: si[(si.series == s) & (si.feature == tw.FIG3CD[panel])].r.iloc[0] for s in (SUBSET, PREDICTED)}
    fig.update_layout(margin=dict(t=tw.ns.mm(19)), title=dict(yref="container", y=1, yanchor="top", pad=dict(t=tw.ns.mm(1.5))))
    tw.subtitle(fig, "Original (full): " + tw.readable(tw.FIG3CD[panel]) + " (the paper's feature).<br>"
                + "<br>".join(f"{LABELS[s]}: stand-in {tw.readable(used[(s, panel)])} (r = {r[s]:.2f})" for s in (SUBSET, PREDICTED)),
                above_mm=1.5).show()
'''),
        md('', id="sum-3cdown"),
    ]


def umap_own_notebook():
    return [
        md('''
# cpg0039 — Fig 4A (DILI UMAP), three-way, own feature selection

The authors' UMAP (`combat_util.generate_x_y_umap`: 100 runs, cosine, 15 neighbours, min_dist 0.5;
Orphenadrine 1 µM and Lactose left out, Non-treated kept as in the 2025 revision) fitted **on each
series' own file**: each series gets its own map from its own features. Original (full), 3 plates =
the published file's 2022 wells, map refitted on them. The main notebook (`UMAP_Plots_3way.ipynb`)
instead places the subsets (published-list version) into the Original (full) map.

Because every series has its own map, wells cannot be compared across maps (no "distance to the same
well"); the number compared is how well each map keeps treatments together: **same treatment as
nearest well %** (13 treatments; chance about 8 %). The authors' plotting calls are replaced by the
three-way figure (one panel per series).
'''),
        md(DILI_SERIES_MD),
        md(OWN_MD.format(main="UMAP_Plots_3way.ipynb")),
        md(RANDOM_MD),
        setup(UMAP_AUTHORS_IMPORTS),
        md('## Feature-selection check (DILI; details and cell counts in `UMAP_Plots_3way.ipynb`)'),
        code('''
fs_result, fs_dropped = tw.show_feature_selection("dili", details=False)
pub456 = tw.features(tw.read_dili(FULL))
pd.DataFrame({tw.LABELS_DILI[s]: {"own features": len(tw.features(tw.read_dili(s))),
                                  "of the map's 456 published features": len(set(tw.features(tw.read_dili(s))) & set(pub456))}
              for s in tw.DILI_SERIES})
'''),
        md('## 1. The authors\' UMAP on each series\' own file'),
        code('''
n_neighbors_input = 15
min_dist_input = 0.5
metric = 'cosine'
number_of_iterations=100
filter_out=['Orphenadrine 1',
            # 'Non-treated 0',
            'Lactose 1', 'Lactose 10']
own_input, maps = {}, {2: [], 3: []}
for series in tw.DILI_SERIES:  # CellPaintMONO: loop over the series, each on its own file
    df = tw.read_dili(series)
    df, new_col = combat_util.col_generator(df, cols_to_join = ["Metadata_compound", "Metadata_concentration_uM"])
    df_filtered = df.query(f'{new_col} not in {filter_out}').reset_index(drop=True)
    own_input[series] = df_filtered
    print(tw.LABELS_DILI[series], len(df_filtered), "wells,", len(tw.features(df_filtered)), "features")
    for k in (2, 3):
        m = combat_util.generate_x_y_umap(df_filtered, n_neighbors=n_neighbors_input, min_dist=min_dist_input, metric=metric,
                                          iterate=True, number_runs=number_of_iterations, n_components=k)
        maps[k].append(m.assign(series=series))
coords2, coords3 = pd.concat(maps[2], ignore_index=True), pd.concat(maps[3], ignore_index=True)
'''),
        code('''
tw.umap_figure(coords2, tw.DILI_SERIES, "DILI wells, each series in its own UMAP (2D), own feature selection", background=False).show()
tw.umap_figure(coords3, tw.DILI_SERIES, "Each series' own 3D UMAP, axes 1 and 2, own feature selection", background=False).show()
'''),
        md('## 2. Key number in three versions, with seeds 0–9'),
        code('''
# Own maps (above, seed 0) and the main notebook's route: subsets (published list) placed into the Original (full) map
def placed(seed, k):
    others = {s: own_input_pub[s] for s in (SUBSET, PREDICTED)}
    c = tw.umap_place(own_input[FULL], others, n_components=k, seed=seed)
    return pd.concat([c, c[(c.series == FULL) & c.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)

own_input_pub = {}
for s in (SUBSET, PREDICTED):
    d, c = combat_util.col_generator(tw.read_dili(s, variant="published_features"), cols_to_join=["Metadata_compound", "Metadata_concentration_uM"])
    own_input_pub[s] = d.query(f'{c} not in {filter_out}').reset_index(drop=True)

from umap import UMAP
col = "same treatment as nearest well (%)"
rows = []
for seed in range(10):
    for k in (2, 3):
        own = []
        for s in tw.DILI_SERIES:
            d = own_input[s]
            emb = UMAP(n_components=k, random_state=seed, **tw.UMAP_PARAMS).fit_transform(d[tw.features(d)])
            own.append(pd.DataFrame(emb, columns=[str(i) for i in range(k)]).assign(
                **d[["Metadata_Plate", "Metadata_Well", "Metadata_compound", "Metadata_concentration_uM"]].to_dict("series"), series=s))
        rows.append(tw.map_numbers(pd.concat(own, ignore_index=True), tw.DILI_SERIES, same_map=False).assign(seed=seed, dims=k, version="own map"))
        rows.append(tw.map_numbers(placed(seed, k), tw.DILI_SERIES).assign(seed=seed, dims=k, version="placed (published list)"))
spread = pd.DataFrame(pd.concat(rows))
spread.to_csv(tw.CHECKS / "fig4A_own_features_seed_spread.csv", index=False)
first = {k: tw.map_numbers(c, tw.DILI_SERIES, same_map=False) for k, c in ((2, coords2), (3, coords3))}
out = []
for k in (2, 3):
    for s in tw.DILI_SERIES:
        r = {"map": f"{k}D", "series": tw.LABELS_DILI[s],
             "own map": first[k].set_index("series").loc[s, col]}
        r["own map, seeds 0–9"] = tw.spread_text(spread.loc[(spread.version == "own map") & (spread.dims == k) & (spread.series == s), col].round(1))
        p = spread[(spread.version == "placed (published list)") & (spread.dims == k) & (spread.series == s)]
        r["placed into full map (published list)"] = p.loc[p.seed == 0, col].iloc[0]
        r["placed, seeds 0–9"] = tw.spread_text(p[col].round(1))
        out.append(r)
key = pd.DataFrame(out).set_index(["map", "series"])
key.round(1)
'''),
        md('', id="sum-umapown"),
    ]


def hdbscan_own_notebook():
    return [
        md('''
# cpg0039 — Fig 4B (HDBSCAN on the DILI UMAP), three-way, own feature selection

The authors' `HDBSCAN.ipynb` route on **each series' own file**: 3D UMAP (50 runs, cosine, 15
neighbours, min_dist 0.5) of the drug wells (Orphenadrine 1 µM, Non-treated and Lactose left out),
HDBSCAN (min_samples 6, min_cluster_size 10), agreement of the clusters with the drug (ARI, AMI;
0 = no better than chance, 1 = clusters are exactly the drugs). Each series has its own map.
The main notebook (`HDBSCAN_3way.ipynb`) places the subsets (published-list version) into the
Original (full) map; it also shows this own route as a side table (section 2b), repeated here as the
main result. Published (saved notebook output): ARI 0.229, AMI 0.388, 81.8 % of wells clustered.
'''),
        md(DILI_SERIES_MD),
        md(OWN_MD.format(main="HDBSCAN_3way.ipynb")),
        md(RANDOM_MD),
        setup(UMAP_AUTHORS_IMPORTS + '''
import hdbscan
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from sklearn.decomposition import PCA
'''),
        md('## Feature-selection check (DILI; details and cell counts in `UMAP_Plots_3way.ipynb`)'),
        code('fs_result, fs_dropped = tw.show_feature_selection("dili", details=False)'),
        md('''
## 1. The authors' cells on each series' own file

The authors' UMAP and HDBSCAN cells per series, with their scoring cells (ARI/AMI on all wells and on
the clustered wells, % clustered, k-means with their settings) in one function.
'''),
        code('''
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

def scores(coords, drugs):
    """The authors' cells 11-15 and 22-24 on one set of 3D coordinates."""
    result_array = coords[['0', '1', '2']].to_numpy()
    hdbscan_labels = hdbscan.HDBSCAN(min_samples=6, min_cluster_size=10, metric='euclidean').fit_predict(result_array)
    clustered = (hdbscan_labels >= 0)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=20, algorithm="elkan")
    kmeans_labels = kmeans.fit_predict(result_array)
    return hdbscan_labels, {
        "wells": len(drugs), "clusters": len(set(hdbscan_labels) - {-1}),
        "ARI": adjusted_rand_score(drugs, hdbscan_labels), "AMI": adjusted_mutual_info_score(drugs, hdbscan_labels),
        "ARI clustered": adjusted_rand_score(drugs[clustered], hdbscan_labels[clustered]),
        "AMI clustered": adjusted_mutual_info_score(drugs[clustered], hdbscan_labels[clustered]),
        "% clustered": 100 * np.sum(clustered) / len(drugs),
        "k-means ARI": adjusted_rand_score(drugs, kmeans_labels), "k-means NMI": normalized_mutual_info_score(drugs, kmeans_labels)}

n_neighbors_input = 15
min_dist_input = 0.5
metric = 'cosine'
number_of_iterations=50
filter_out=['Orphenadrine 1', 'Non-treated 0', 'Lactose 1', 'Lactose 10']

def filtered(series, variant="own"):
    d = tw.read_dili(series, variant=variant)
    d, c = combat_util.col_generator(d, cols_to_join=["Metadata_compound", "Metadata_concentration_uM"])
    return d.query(f'{c} not in {filter_out}').reset_index(drop=True)

rows, labels_own, own_input = [], {}, {}
for s in tw.DILI_SERIES:  # CellPaintMONO: loop over the series, each on its own file
    df_filtered = filtered(s)
    own_input[s] = df_filtered
    df_3d = combat_util.generate_x_y_umap(df_filtered, n_neighbors=n_neighbors_input,
                                          min_dist=min_dist_input, metric=metric, iterate=True,
                                          number_runs=number_of_iterations, n_components=3)
    lab, sc = scores(df_3d, df_filtered["Metadata_compound"].to_numpy())
    labels_own[s] = df_3d.assign(cluster=lab)
    rows.append({"series": tw.LABELS_DILI[s], "features": len(tw.features(df_filtered)), **sc})
own_scores = pd.DataFrame(rows)
own_scores.round(3)
'''),
        code('''
# Which drugs share a cluster: wells per drug (rows) and HDBSCAN cluster (columns; -1 = not clustered)
for s in tw.DILI_SERIES:
    display(Markdown(f"**{tw.LABELS_DILI[s]}** (own map)"))
    display(pd.crosstab(labels_own[s]["Metadata_compound"], labels_own[s]["cluster"]))
'''),
        code('''
import plotly.graph_objects as go
from plotly.subplots import make_subplots
fig = make_subplots(rows=1, cols=4, subplot_titles=[tw.LABELS_DILI[s] for s in tw.DILI_SERIES], horizontal_spacing=0.04)
palette = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB", "#000000"]
for i, s in enumerate(tw.DILI_SERIES, start=1):
    d = labels_own[s]
    for k, (cl, g) in enumerate(sorted(d.groupby("cluster"), key=lambda t: t[0])):
        fig.add_trace(go.Scatter(x=g["0"], y=g["1"], mode="markers", showlegend=False, hovertext=g["Metadata_compound"],
                                 marker=dict(size=3.5, color="rgb(200,200,200)" if cl < 0 else palette[cl % len(palette)],
                                             line=dict(color=tw.color(FULL if s == FULL3 else s), width=0.5))), row=1, col=i)
    fig.update_xaxes(showticklabels=False, row=1, col=i)
    fig.update_yaxes(showticklabels=False, row=1, col=i)
fig.update_layout(title="HDBSCAN clusters, each series in its own 3D map (own feature selection)",
                  width=tw.ns.mm(180), height=tw.ns.mm(62), margin=dict(l=tw.ns.mm(3), r=tw.ns.mm(2), t=tw.ns.mm(16), b=tw.ns.mm(4)))
fig = tw.ns.apply(fig)
for i, s in enumerate(tw.DILI_SERIES):
    fig.layout.annotations[i].font.color = tw.color(FULL if s == FULL3 else s)
fig.update_layout(height=tw.ns.mm(66), margin=dict(t=tw.ns.mm(20)))
tw.subtitle(fig, "Axes: UMAP 1 (x), UMAP 2 (y) of each series' own map. Colour = cluster within each panel<br>"
            "(numbers differ between panels), grey = not clustered; outline = series.", above_mm=7).show()
'''),
        md('''
## 2. Key number in three versions, with seeds 0–9

Own map (above) vs the main notebook's route (subsets, published list, placed into the Original (full)
map fitted with the same seed); Original (full), 3 plates in the placed route = the 2022 wells of the
5-plate map. UMAP seeds 0–9, one run per seed (the authors' 50 runs with one seed are the same map).
'''),
        code('''
from umap import UMAP
pub_input = {s: filtered(s, "published_features") for s in (SUBSET, PREDICTED)}
rows = []
for seed in range(10):
    c = tw.umap_place(own_input[FULL], pub_input, n_components=3, seed=seed)
    c = pd.concat([c, c[(c.series == FULL) & c.Metadata_Plate.isin(tw.DILI_PLATES_2022)].assign(series=FULL3)], ignore_index=True)
    for s in tw.DILI_SERIES:
        cs = c[c.series == s].reset_index(drop=True)
        rows.append({"route": "placed (published list)", "series": s, "seed": seed, **scores(cs, cs["Metadata_compound"].to_numpy())[1]})
        d = own_input[s]
        emb = UMAP(n_components=3, random_state=seed, **tw.UMAP_PARAMS).fit_transform(d[tw.features(d)])
        rows.append({"route": "own map", "series": s, "seed": seed,
                     **scores(pd.DataFrame(emb, columns=["0", "1", "2"]), d["Metadata_compound"].to_numpy())[1]})
spread = pd.DataFrame(rows)
spread.to_csv(tw.CHECKS / "fig4B_own_features_seed_spread.csv", index=False)
out = []
for s in tw.DILI_SERIES:
    r = {"series": tw.LABELS_DILI[s], "ARI, own map": own_scores.set_index("series").loc[tw.LABELS_DILI[s], "ARI"],
         "clusters, own map": own_scores.set_index("series").loc[tw.LABELS_DILI[s], "clusters"]}
    o = spread[(spread.route == "own map") & (spread.series == s)]
    p = spread[(spread.route == "placed (published list)") & (spread.series == s)]
    r["ARI, own map, seeds 0–9"] = tw.spread_text(o["ARI"].round(3))
    r["ARI, placed (published list)"] = p.loc[p.seed == 0, "ARI"].iloc[0]
    r["ARI, placed, seeds 0–9"] = tw.spread_text(p["ARI"].round(3))
    r["% clustered, own map"] = own_scores.set_index("series").loc[tw.LABELS_DILI[s], "% clustered"]
    r["% clustered, placed"] = p.loc[p.seed == 0, "% clustered"].iloc[0]
    out.append(r)
key = pd.DataFrame(out).set_index("series")
key.round(3)
'''),
        md('', id="sum-hdbown"),
    ]


# ================================================================================== key figures
# Only the key figures, from the other notebooks' saved results or a quick median over wells.

def key_figures_notebook():
    return [
        md('''
# cpg0039 — key figures

Fig 3B, 3C, 3D (AgNP) and Fig 4E, 4F (DILI), three series: Original (full), Original (subset),
MicroSplit (subset). For Fig 3B/3C/3D the subsets are read from their **published feature list**
version, because their own feature selection keeps only 1–2 of the paper's 8 Fig 3B features and
neither keeps the 3C or 3D feature.

Each section says which notebook computes the data; the settings to tweak are at the top of each
code cell. Figures are plotly, `cellpaintmono.plotting.figure_style`, Wong colours.
'''),
        setup('''
import numpy as np
import pandas as pd
'''),
        md('''
## Fig 3B — AgNP fold change of the paper's 8 features

Computed in `Fold_change_3way.ipynb` (median of the Ag100 0.556 + 1.111 µM wells minus median of
the Non-treated wells). All 8 change in the same direction in all three series; the sizes differ by
up to about 2× (e.g. SpatialMoment −5.75 / −3.55 / −2.81; Entropy_20 5.70 / 3.80 / 2.01). Plate 211008
of the subsets is normalised to its 9 control wells (D-39-1); before, with 3, the subsets differed far
more (SpatialMoment −8.39 / −12.37).
'''),
        code('''
# --- settings
WIDTH_MM, HEIGHT_MM = 180, None      # None = automatic (30 + 4.4 per feature, capped at 225)
BOLD = list(tw.FIG3CD.values())      # features drawn in bold (the Fig 3C / 3D features)
SERIES = SERIES_ORDER                # which series to draw

fc8 = pd.DataFrame({s: tw.fold_change_pub8(s) for s in SERIES})
fig = tw.fold_change_figure(fc8, "Fig 3B: AgNP fold change of the paper's 8 features")
fig.update_layout(width=tw.ns.mm(WIDTH_MM), **({"height": tw.ns.mm(HEIGHT_MM)} if HEIGHT_MM else {}))
fig.show()
fc8.rename(columns=LABELS).round(2)
'''),
        md('''
## Fig 3C and 3D — one feature per well across the Ag100 doses

Computed in `Fig3CD_statistics_3way.ipynb` (stars read from `three_way/checks/fig3CD_tests_3way.csv`;
the authors' helper picks Mann-Whitney here). Original (full) matches the paper exactly (3C at
0.069–1.111 µM, 3D at 0.139–1.111 µM); both subsets are significant at fewer doses (3C at
0.139–1.111 µM in Original (subset) and 0.278–1.111 µM in MicroSplit (subset); 3D at 0.556–1.111 µM in both).
'''),
        code('''
# --- settings
WIDTH_MM, HEIGHT_MM = 180, 80
PANELS = ["3C", "3D"]                # which panels to draw
SERIES = SERIES_ORDER
YRANGE = {"3C": None, "3D": None}    # e.g. {"3C": (-20, 40)} to clip the y axis

stats = pd.read_csv(tw.CHECKS / "fig3CD_tests_3way.csv")
wells = {s: tw.agnp_groups(tw.read_agnp(s, variant="published_features")).assign(series=s) for s in SERIES}
long = pd.concat(wells.values(), ignore_index=True)
for panel in PANELS:
    feature = tw.FIG3CD[panel]
    fig = tw.dose_box_figure(long, feature, stats[stats.panel == panel],
                             f"Fig {panel}: {tw.readable(feature)} per well (* p < 0.05 vs negative control)")
    fig.update_layout(width=tw.ns.mm(WIDTH_MM), height=tw.ns.mm(HEIGHT_MM))
    if YRANGE.get(panel):
        fig.update_yaxes(range=YRANGE[panel])
    fig.show()
'''),
        md('''
## Fig 4E — feature groups of the matching features, per drug

Computed in `Fig4EF_feature_subgroups_3way.ipynb` (random forest top 100 ∩ Morpheus 50 + 50;
`three_way/checks/fig4E_subgroup_percent_3way.csv`). Original (full) matches the paper within 0–6
points; the subsets differ from Original (full) by at most 5–18 (Original (subset)) and 8–21
(MicroSplit (subset)) points per drug. Texture is the largest group in every series.
'''),
        code('''
# --- settings
WIDTH_MM = 180                       # height follows the number of panel rows
DRUGS = ["Aspirin", "Amiodarone", "Cyclophosphamide", "Etoposide", "Lovastatin", "Orphenadrine"]
SERIES = SERIES_ORDER
SHOW_PAPER = True                    # the paper's values as open diamonds

PUB_4E = pd.DataFrame({  # read from published Fig 4E (percent, rounded; '-' = 0)
    "Aspirin":          [12, 38, 12, 10, 4, 23],
    "Amiodarone":       [22, 54, 2, 8, 0, 14],
    "Cyclophosphamide": [21, 49, 9, 4, 2, 15],
    "Etoposide":        [11, 33, 27, 0, 0, 29],
    "Lovastatin":       [12, 52, 14, 14, 2, 6],
    "Orphenadrine":     [20, 38, 12, 8, 10, 12]}, index=tw.GROUPS).T

pct = pd.read_csv(tw.CHECKS / "fig4E_subgroup_percent_3way.csv")
fig = tw.subgroup_figure(pct, "Fig 4E: % of the matching features in each feature group (◇ paper)",
                         DRUGS, published=PUB_4E if SHOW_PAPER else None, series_list=SERIES, labels=LABELS,
                         paper_label="Paper (published values)")
fig.update_layout(width=tw.ns.mm(WIDTH_MM))
fig.show()
pct[pct.series.isin(SERIES)].assign(series=lambda d: d.series.map(LABELS)).set_index(["drug", "series"])[["n_matching"] + tw.GROUPS].round(0)
'''),
        md('''
## Fig 4F — etoposide and orphenadrine, increased vs decreased features

The matching features of `Fig4EF_feature_subgroups_3way.ipynb`
(`three_way/checks/fig4E_matching_features_3way.csv`), split by the sign of (median treated −
median controls), recomputed here from each series' profiles. Etoposide: the features that go up
are mostly Texture (57 / 57 / 52 %), those that go down mostly Granularity (42 / 52 / 58 %). The
AreaShape share of the "down" features is 46 % in Original (full), as in the paper, but 24 % in
Original (subset) and 5 % in MicroSplit (subset).
'''),
        code('''
# --- settings
WIDTH_MM = 180
PANELS = ["Etoposide, increased", "Etoposide, decreased", "Orphenadrine, increased", "Orphenadrine, decreased"]
SERIES = SERIES_ORDER
SHOW_PAPER = True

PUB_4F = {("Etoposide", "increased"): {"Intensity": 24, "Texture": 57, "Granularity": 10, "AreaShape": 10},
          ("Etoposide", "decreased"): {"Texture": 12, "Granularity": 42, "AreaShape": 46},
          ("Orphenadrine", "increased"): {"Intensity": 16, "Texture": 40, "Granularity": 20, "RadialDistribution": 8, "Correlation": 4, "AreaShape": 12},
          ("Orphenadrine", "decreased"): {"Intensity": 24, "Texture": 36, "Granularity": 4, "RadialDistribution": 8, "Correlation": 16, "AreaShape": 12}}

matching = pd.read_csv(tw.CHECKS / "fig4E_matching_features_3way.csv")
rows = []
for s in SERIES:
    data = tw.read_dili(s)
    data = data[~((data.Metadata_compound == "Orphenadrine") & (data.Metadata_concentration_uM == 1))]
    for drug in ["Etoposide", "Orphenadrine"]:
        d = data.query(f"Metadata_compound in {[drug, 'Lactose', 'Non-treated']}")
        feats = matching.loc[(matching.series == s) & (matching.drug == drug), "feature"].tolist()
        med = d.groupby("Metadata_control_type")[feats].median()
        fc = med.loc["trt"] - med.loc["negcon"]
        for direction, lst in [("increased", fc[fc > 0].index), ("decreased", fc[fc < 0].index)]:
            rows.append({"series": s, "panel": f"{drug}, {direction}", "n": len(lst),
                         **tw.subgroup_percent(list(lst))})
f4f = pd.DataFrame(rows)
pub4f = pd.DataFrame({f"{d}, {k}": {g: v.get(g, 0) for g in tw.GROUPS} for (d, k), v in PUB_4F.items()}).T
fig = tw.subgroup_figure(f4f, "Fig 4F: feature groups of the increased / decreased matching features (◇ paper)",
                         PANELS, panel_col="panel", published=pub4f if SHOW_PAPER else None, series_list=SERIES, labels=LABELS,
                         paper_label="Paper (published values)")
fig.update_layout(width=tw.ns.mm(WIDTH_MM))
fig.show()
f4f.assign(series=f4f.series.map(LABELS)).set_index(["panel", "series"]).round(0)
'''),
    ]


NOTEBOOKS = {
    "tSNE_3way.ipynb": tsne_notebook,
    "Random_Forest_3way.ipynb": rf_notebook,
    "Compare_RandomForest_Morpheus_3way.ipynb": compare_notebook,
    "Fold_change_3way.ipynb": fold_notebook,
    "Fig3CD_statistics_3way.ipynb": fig3cd_notebook,
    "UMAP_Plots_3way.ipynb": umap_notebook,
    "HDBSCAN_3way.ipynb": hdbscan_notebook,
    "random_forest_iterations_3way.ipynb": rf_iterations_notebook,
    "Fig4EF_feature_subgroups_3way.ipynb": fig4ef_notebook,
    "Fold_change_3way_own_features.ipynb": fold_own_notebook,
    "Fig3CD_statistics_3way_own_features.ipynb": fig3cd_own_notebook,
    "UMAP_Plots_3way_own_features.ipynb": umap_own_notebook,
    "HDBSCAN_3way_own_features.ipynb": hdbscan_own_notebook,
    "key_figures.ipynb": key_figures_notebook,
}

# Plain-language summaries {notebook: {cell id: markdown}}, written from the numbers in a first
# run's outputs and put into the executed notebooks by --summaries.
AGNP_FS = '''
**In plain words:** each series picked its own feature list from its own data, and the lists differ.
Original (full) keeps 339 features, Original (subset) 435 and MicroSplit (subset) 453. 250 features are
kept by both Original (full) and Original (subset), 268 by both Original (full) and MicroSplit (subset); the
two subsets share 332. Almost all removals come from the "near-copy" rule (correlation: 1411 / 1315 / 1299
features removed); the "value above 500" rule removes 18 / 12 / 15. Of the paper's 8 Fig 3B features,
Original (subset) keeps 3 (Solidity, IntegratedIntensity, MassDisplacement) and MicroSplit (subset) 2
(Solidity, MassDisplacement); neither subset keeps the Fig 3C or Fig 3D feature. That is why Fig 3B
(paper's 8), 3C and 3D also use the "published feature list" version of the subsets. (Before plate 211008
was normalised to its 9 control wells, D-39-1, the subsets kept 413 / 431 features, shared 289, and lost 64 /
73 to the "value above 500" rule: most of those extreme values came from 211008.)
'''

AGNP_CELLS = '''
**In plain words:** a subset well has about a quarter of the cells, as expected from imaging 4 of 16
fields. Non-treated wells: Original (full) median 404 cells, both subsets 102; scaled ×4 that is 410
for both subsets, so the subsets see the same cell density. Ag100 at 1.111 µM kills most cells: Original
(full) median 124, subsets 27 and 26 (scaled: 108 and 104). Original (full) wells used on average 15.1
fields (at least 9), so the ×4 scaling is close but not exact. MicroSplit (subset) counts match Original (subset)
almost exactly (medians 102 vs 102 and 26 vs 27), i.e. the predicted images find the same nuclei.
'''

DILI_FS = '''
**In plain words:** again each series keeps a different feature list. Original (full) keeps 456 features
(the published file), Original (subset) 481, MicroSplit (subset) 497. Original (full) and Original (subset)
share 361; Original (full) and MicroSplit (subset) share 353; the two subsets share 395. Most removals are
near-copies (correlation: 1292 / 1260 / 1257). Original (subset) also loses the 11 vesicle-shape features
that are blank in etoposide wells B9/B10 of plate 220607; 5 of these 11 are among Original (full)'s 456.
The Fig 4A/4B maps therefore use the subsets' "published feature list" version (456 features).
'''

DILI_CELLS = '''
**In plain words:** on the three 2022 plates, Non-treated wells hold a median of 752 cells in Original
(full) and 122 / 121 in the subsets (4 of 25 fields); scaled ×6.25 that is 766 and 756, the same density.
Etoposide wells (the most toxic drug here): 438 in Original (full), 72 / 74 in the subsets (scaled 450 / 466).
Original (full) wells used on average 24.1 of 25 fields (at least 18). Over all 5 plates the Non-treated
median of Original (full) is lower (607), because the 2023 plates have fewer cells per well; the subsets
have no 2023 plates (those images are lost), so compare them with the 3-plate numbers.
'''

SUMMARIES = {
    "tSNE_3way.ipynb": {"sum-fs": AGNP_FS, "sum-cells": AGNP_CELLS, "sum-tsne": '''
**In plain words:** in the paper's t-SNE, wells of the same Ag100 dose sit together. We measure this as
"how often is a well's nearest neighbour in the map a well of the same dose": Original (full) 32.2 %,
Original (subset) 22.2 %, MicroSplit (subset) 22.2 % (90 wells each, perplexity 60, seed 42). With seeds
0–9 the numbers move a lot: Original (full) 25.6–36.7 % (median 28.4), Original (subset) 16.7–28.9 %
(median 18.9), MicroSplit (subset) 18.9–27.8 % (median 23.3). So the two subsets group doses about equally
well, somewhat less than Original (full), and the seed ranges overlap. The authors' "100 runs" all use the
same seed and give the same map (largest spread over the runs about 0.00001), so their error bars show no
real variation.
'''},
    "Random_Forest_3way.ipynb": {"sum-rf": '''
**In plain words:** the random forest separates Ag100 from Non-treated wells perfectly in every series
(accuracy 1.0). But the features it ranks highest differ. Of the paper's 8 Fig 3B features, Original
(full) has all 8 in its top 30; the subsets have none in their own top 30 (they kept only 3 and 2 of the 8).
With seeds 0–9: Original (full) 2–7 of the 8 (median 6), the subsets 0–2 and 0–1. Top-30 lists shared with
Original (full): Original (subset) 2 features (seeds 1–5), MicroSplit (subset) 5 (seeds 2–5); the two
subsets share 9 of 30. Several features tie at exactly the same importance around rank 30 (11 in Original
(full), 15 in MicroSplit (subset)), so which ones make the cut can flip by rounding. Read: the subsets still
separate treated from untreated, but through different features, partly because their own feature lists
already lack most of the paper's 8.
'''},
    "Compare_RandomForest_Morpheus_3way.ipynb": {"sum-venn": '''
**In plain words:** "matching features" are those picked by both the random forest (top 30) and Morpheus
(15 up + 15 down). Original (full) gets 18, Original (subset) 16, MicroSplit (subset) 17 (seeds 0–9:
15–21, 11–17, 13–18). The paper shows 22 / 8 / 22 in its Venn diagram; Original (full) does not reproduce
that exactly (already found in our A3 reproduction). Of the paper's 8 features, 5 are among Original
(full)'s matching features and none among either subset's. The matching lists barely overlap with Original
(full): Original (subset) shares 1 feature, MicroSplit (subset) 2; the two subsets share 6.
'''},
    "Fold_change_3way.ipynb": {"sum-fc8": '''
**In plain words:** for the paper's 8 features (subsets using the published feature list), all three series
agree on the direction: 7 go up with Ag100 and SpatialMoment goes down. Fold change, full / subset /
MicroSplit: Entropy_20 5.70 / 3.80 / 2.01; MassDisplacement 5.48 / 6.43 / 4.83; Entropy_5 4.22 / 2.20 / 1.15;
Granularity 3.85 / 4.04 / 5.23; Contrast 3.18 / 2.61 / 2.89; IntegratedIntensity 2.50 / 3.82 / 4.10;
Solidity 1.75 / 1.93 / 1.68; SpatialMoment −5.75 / −3.55 / −2.81. The two subsets now differ by 0.9 on
average (before the plate-211008 fix, D-39-1: 2.6) and from Original (full) by 1.2 (Original (subset)) and
1.7 (MicroSplit (subset)) (before: 2.2 and 2.9). The texture entropy features stay smaller in MicroSplit
(about half of Original (subset)).
''', "sum-fcown": '''
**In plain words:** with each series' own matching features, the lists hardly overlap (see the Venn
notebook), so the bars name different features. Where the same feature appears, the values from the own
files are close to the published-list values (Original (subset): MassDisplacement 6.40 vs 6.43,
IntegratedIntensity 3.82 vs 3.82, Solidity 1.92 vs 1.93; MicroSplit (subset): MassDisplacement 4.84 vs 4.83,
Solidity 1.68 vs 1.68).
'''},
    "Fig3CD_statistics_3way.ipynb": {"sum-3cd": '''
**In plain words:** the authors' test (normality check, then Mann-Whitney for every series here) gives
exactly the paper's stars for Original (full): Fig 3C feature significant from 0.069 to 1.111 µM, Fig 3D
feature from 0.139 to 1.111 µM. The subsets have far fewer cells per well, so fewer doses pass: Original
(subset) 3C at 0.139–1.111 µM (4 doses), MicroSplit (subset) at 0.278–1.111 µM (3); 3D at 0.556 and 1.111 µM
in both. The direction is the same at every significant dose. With a t-test instead, Original (subset) is
significant at all 5 published 3C doses. MicroSplit's changes are smaller (3C at 1.111 µM: median +2.8
against +6.0 in Original (subset) and +7.0 in Original (full)). Before plate 211008 was normalised to its 9
control wells (D-39-1), MicroSplit's 3D values reached −253 (now −5.5) and Original (subset)'s −35 (now −9.8).
'''},
    "UMAP_Plots_3way.ipynb": {"sum-fs": DILI_FS, "sum-cells": DILI_CELLS, "sum-umap": '''
**In plain words:** section 3 is the authors' map (456 features). The map that the subsets are placed into
(section 4) is fitted on Original (full) with the 446 features both subsets have (D-39-2): before, it was
the authors' map exactly and Original (subset) lost its two etoposide wells B9/B10 instead. With 10
features fewer UMAP lays the map out differently (points move by up to 27 units), so the section-4 numbers
for Original (full) also changed a little (5 plates 34.2 → 31.5 %). Placed into it, the subset wells land in
the right general area (etoposide apart, orphenadrine with lovastatin). Same-treatment nearest neighbour
(2D, seed 0): Original (full) 5 plates 31.5 %, 3 plates 24.3 %, Original (subset) 35.7 %, MicroSplit
(subset) 24.3 %; seeds 0–9: 28.8–34.2, 24.3–37.4, 18.3–35.7, 20.0–33.9 (medians 32.2, 27.4, 26.6, 24.3). A
subset well sits from its own Original (full) well about a third of a typical distance between two wells:
Original (subset) 35.7 % (seeds 30.4–35.7), MicroSplit (subset) 33.7 % (28.4–34.0). In 3D: same-treatment
neighbour 35.2 / 30.4 / 27.8 / 24.3 %; distance to own well 34.4 % and 33.7 %. So the two subsets end up
about equally far from Original (full), and the seed ranges of all series overlap.
'''},
    "random_forest_iterations_3way.ipynb": {"sum-rfit": '''
**In plain words:** the random forest picks its top 30 features per drug. Original (full) on 5 plates and
on the 3 imaged plates share 8–16 of 30 per drug (10 for all drugs together), so even dropping two plates
changes the list a lot. Against Original (full), 3 plates, the subsets share few: Original (subset) 2–9
per drug (3 for all drugs), MicroSplit (subset) 3–6 (3 for all drugs). Etoposide and orphenadrine, the
drugs with the strongest effect, give the most shared features (Original (subset) 7 and 9, MicroSplit 6
and 4). Seeds 0–9 confirm the pattern (Original (subset) 2–12, MicroSplit 1–10 per drug). The test accuracies
printed above swing between 0.56 and 1.0 because each test set holds only a few wells.
'''},
}

SUMMARIES["HDBSCAN_3way.ipynb"] = {"sum-hdbscan": '''
**In plain words:** HDBSCAN groups wells on the UMAP map; ARI says how well the groups match the drugs
(1 = perfect, 0 = no better than chance). The authors' notebook on Original (full), 5 plates, reproduces our
A3 result: ARI 0.221, 79 % of wells in a group. Section 2a uses the map fitted on the 446 features both
subsets have (D-39-2; before, the authors' map, with B9/B10 left out of Original (subset)): ARI 0.215 (5
plates), 0.360 (Original (full), 3 plates), 0.312 (Original (subset), now all 99 wells) and 0.294 (MicroSplit
(subset)). Seeds 0–9: 0.349–0.413, 0.175–0.316 and 0.112–0.319. Which drugs group together: Original (full),
3 plates finds etoposide on its own and lovastatin + orphenadrine together; MicroSplit (subset) finds the same
three groups; Original (subset) also separates etoposide, but puts half of lovastatin in a group of its own
and leaves all orphenadrine wells unclustered. With each series' own map (2b, unchanged) the scores are 0.336
/ 0.154 / 0.249. So both subsets are a little below Original (full), 3 plates, and their seed ranges overlap.
'''}

SUMMARIES["Fig4EF_feature_subgroups_3way.ipynb"] = {"sum-4e": '''
**In plain words:** per drug, about 50–65 features are picked by both the random forest and Morpheus
in every series, and we ask which feature groups they belong to. Original (full) on 5 plates matches the
paper exactly for amiodarone and etoposide and within 2–6 points for the rest. On the 3 imaged plates alone,
Original (full) already moves by up to 25 points (lovastatin), so the fair yardstick for the subsets is
Original (full), 3 plates. Against it, Original (subset) differs by at most 3–14 points per drug and
MicroSplit (subset) by 4–21 points (largest: lovastatin, 20.5). Texture is the biggest group for every drug
in every series (41–59 %). The etoposide pattern (Texture + Granularity + AreaShape, almost no AO-Red) is
kept in both subsets: Granularity 32 % in Original (full), 3 plates, 27 % in Original (subset), 29 % in
MicroSplit (subset). The individual features differ more than the group shares: of the ~50 matching
features of Original (full), 3 plates, the subsets share 9–24 (Original (subset)) and 9–25 (MicroSplit
(subset)); etoposide shares the most (24 and 25).
Note on the authors' "top 100" random-forest features (table "Ties at the top 100 cut"): for most drugs
fewer than 100 features have any importance at all (e.g. etoposide 51–61, amiodarone 69–83), so the rest of
the top 100 are features with importance exactly 0, picked by sort order from about 400 tied features. This
is in the authors' method in every series alike.
''', "sum-4f": '''
**In plain words:** for etoposide, the features that go up are mostly Texture (paper 57 %; Original (full),
3 plates 56 %; Original (subset) 57 %; MicroSplit (subset) 52 %), and the features that go down are mostly
Granularity (paper 42 %; 52 / 52 / 58 %). The paper's second "down" group, AreaShape (46 %), is smaller on
the 3 plates (22 %), in Original (subset) (24 %) and much smaller in MicroSplit (subset) (5 %). For
orphenadrine, Texture leads in both directions in all series (28–50 %). So the main story of Fig 4F holds in
both subsets; MicroSplit loses the shape part of the etoposide "down" signal.
''', "sum-seed": '''
**In plain words:** with seeds 0–9, the number of matching features moves by about ±5 (e.g. etoposide:
45–60 in Original (full), 5 plates; 46–56 in Original (subset); 49–54 in MicroSplit (subset)) and the
Texture share by about ±5–10 points. The ranges of the three series mostly overlap, so most of the
differences in Fig 4E between Original (subset) and MicroSplit (subset) are within the seed noise.
Supp. S12 numbers: AO-Red share of amiodarone's features 52 % (5 plates; paper 52), 48 % (3 plates), 54 %
(Original (subset)), 55 % (MicroSplit (subset)); of lovastatin's 87 % (paper 90), 62 %, 70 %, 77 %;
amiodarone and lovastatin share 30 % (paper 30), 12 %, 20 %, 20 %.
'''}


# own-feature notebooks
SUMMARIES["Fold_change_3way_own_features.ipynb"] = {"sum-fc8own": '''
**In plain words:** with their own feature lists, the subsets do not have most of the paper's 8
features: Original (subset) kept 3 (Solidity, IntegratedIntensity, MassDisplacement), MicroSplit (subset)
2 (Solidity, MassDisplacement). Every other one was removed by the "near-copy" rule, i.e. the subset kept a
closely related feature instead. For the kept ones the own values equal the published-list values to 0.03
(e.g. Original (subset) MassDisplacement 6.40 vs 6.43; MicroSplit (subset) 4.84 vs 4.83). The stand-ins
(correlation 0.82–1.00 with the paper's feature) all point the same way as Original (full) once their sign
is turned, but their sizes are their own: e.g. for the Fig 3C texture feature (full 5.70) the stand-ins
give 3.08 (Original (subset)) and 1.33 (MicroSplit (subset)).
''', "sum-fctop": '''
**In plain words:** each series' own "best" features (random forest ∩ Morpheus, the 8 with the largest
change) are different sets. Original (full)'s top 8 contain 4 of the paper's 8 features. Neither subset's
top 8 contains any of the paper's 8 or any feature that Original (full) also picked; their top 8 are mostly
AO-Red (acridine orange red) texture and radial-distribution features (largest: Original (subset) Nuclei
Texture InfoMeas1 5_03 −15.0; MicroSplit (subset) Nuclei Texture InfoMeas1 10_00 −11.2).
''', "sum-fckey": '''
**In plain words:** published list vs own selection. With the published list both subsets have all 8 paper
features, all 8 with the same sign as Original (full). With their own selection they have 3 and 2 of them;
using stand-ins, all 8 still point the same way. The Fig 3C feature: full 5.70, published list 3.80 / 2.01,
own stand-in 3.08 / 1.33. The Fig 3D feature: full −5.75, published list −3.55 / −2.81, own stand-in
−3.11 / −2.47 (the same SpatialMoment_2_3 stand-in in both subsets, r = 0.97).
'''}

SUMMARIES["Fig3CD_statistics_3way_own_features.ipynb"] = {"sum-3cdown": '''
**In plain words:** in the subsets' own files neither Fig 3C nor Fig 3D feature exists (both removed by the
"near-copy" rule), so the paper's panels cannot be redrawn from them. Their stand-ins give:
* **3C** (paper and Original (full): significant at 5 doses, 0.069–1.111 µM). Original (subset)'s stand-in
  (InverseDifferenceMoment 20_03, r = −0.82) is significant at 4 doses (0.139–1.111 µM), as the
  published-list version. MicroSplit (subset)'s stand-in (Entropy 5_03, r = 0.88) at 3 doses (0.278–1.111 µM),
  as its published-list version. (Before plate 211008 was normalised to its 9 control wells, D-39-1,
  MicroSplit's stand-in showed no dose effect at all.)
* **3D** (paper and Original (full): 4 doses, 0.139–1.111 µM). Both subsets keep SpatialMoment_2_3 (r = 0.97)
  instead: Original (subset) significant at 3 doses (0.139, 0.556, 1.111), MicroSplit (subset) at 2
  (0.556, 1.111); the published list gave 2 and 2.
At the top dose every version changes in the same direction as Original (full). The stand-in numbers are a
different measurement from the paper's feature, so they show what the subsets' own lists offer, not a
reproduction of the panel.
'''}

SUMMARIES["UMAP_Plots_3way_own_features.ipynb"] = {"sum-umapown": '''
**In plain words:** here each series gets its own map from its own features (Original (subset) 481 features,
MicroSplit (subset) 497; they share only 361 and 353 with the 456 features of the published map). In every
own map the big picture of Fig 4A is there: etoposide sits apart in one corner, orphenadrine and lovastatin
sit together on another side, and the other drugs mix with the controls. How often a well's nearest
neighbour is the same treatment (2D map, seed 0): Original (full) 5 plates 34.2 %, 3 plates 24.3 %,
Original (subset) 29.6 %, MicroSplit (subset) 31.3 %. Placed into the full map (446 shared published
features, D-39-2) the subsets gave 35.7 % and 24.3 %. But the seed matters more than the route: with seeds
0–9 the own maps give 24.3–34.8 % (3 plates), 20.9–31.3 % (Original (subset)) and 14.8–31.3 % (MicroSplit
(subset)); the placed maps 18.3–35.7 % and 20.0–33.9 %. In 3D: own maps 40.0 / 28.7 / 24.3 % (3 plates /
Original (subset) / MicroSplit (subset)), placed 30.4 / 27.8 / 24.3 %. So with their own features both
subsets keep treatments together about as well as with the published list, and the seed-to-seed ranges of
all versions overlap.
'''}

SUMMARIES["HDBSCAN_3way_own_features.ipynb"] = {"sum-hdbown": '''
**In plain words:** clustering each series' own map gives ARI (agreement of clusters with drugs; 1 = perfect,
0 = chance) of 0.221 for Original (full) on 5 plates, 0.336 on its 3 plates, 0.154 for Original (subset) and
0.249 for MicroSplit (subset). Placed into the full map (446 shared published features, D-39-2) they were
0.360, 0.312 and 0.294. So Original (subset) does much better on the published list (0.312) than with its
own features (0.154), MicroSplit (subset) a little better (0.294 vs 0.249). Seeds 0–9 (own maps): 0.336–0.390,
0.145–0.332, 0.224–0.301. Which drugs group together in the own maps: Original (full), 3 plates finds
etoposide on its own and lovastatin + orphenadrine together; MicroSplit (subset) finds the same three groups;
Original (subset) finds only 2 groups, with etoposide mixed in with aspirin, amiodarone and cyclophosphamide.
'''}


def write(name, cells):
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "cpm-cpg0039", "language": "python", "name": "cpm-cpg0039"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    used = set()
    for i, cell in enumerate(nb["cells"]):
        cid = cell.get("id") or f"c{i:02d}"
        assert cid not in used, cid
        used.add(cid)
        cell["id"] = cid
        if cid in SUMMARIES.get(name, {}):
            cell["source"] = SUMMARIES[name][cid].strip("\n")
        elif cid.startswith("sum") and not cell["source"]:
            cell["source"] = "**In plain words:** (written after the first run)"
        cell["source"] = cell["source"].splitlines(keepends=True)
    (HERE / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", HERE / name)


def fill_summaries():
    """Put the summary texts into the executed notebooks (markdown cells only; outputs untouched)."""
    for name, texts in SUMMARIES.items():
        path = HERE / name
        nb = json.loads(path.read_text())
        for cell in nb["cells"]:
            if cell.get("id") in texts:
                cell["source"] = texts[cell["id"]].strip("\n").splitlines(keepends=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print("summaries ->", path)


if __name__ == "__main__":
    if "--summaries" in sys.argv:
        fill_summaries()
    else:
        only = [a for a in sys.argv[1:] if a.endswith(".ipynb")]
        for name, build in NOTEBOOKS.items():
            if not only or name in only:
                write(name, build())
