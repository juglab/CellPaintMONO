"""Write the cpg0000 three-way notebooks (run with any Python; no dependencies).

    python examples/cpg0000/build_3way_notebooks.py [notebook ...] [--keep-outputs]

--keep-outputs only updates the markdown of already executed notebooks (refuses if code changed).

The authors' cells are copied verbatim from the working copies next to this file into
functions of `OUT` (one series' folder) that run once per series. Needed changes are asserted
string replacements, marked `# CellPaintMONO:` in the notebook.

Notebooks (run in this order, kernel cpm-cpg0000):
  1.0.calculate-map-cp_3way.ipynb            mAP tables for every series, both designs; seeds 0-9
  1.1-1.2.calculate-map-cp-orf_3way.ipynb    ORF same / different well position (gene_subset)
  4.visualize-similarities_3way.ipynb        Fig 5a, 5b (gene_subset)
  2.generate-map-figure_3way.ipynb           feature selection, cell counts, Fig 4a/4b/4c, Ext. Data Fig 1
  8.create-main-umap_3way.ipynb              Fig 2 UMAP (both designs); needs 4.* first (cosine list)
  key_figures.ipynb                          Fig 4a (both designs), Fig 5b, from the saved tables
"""

import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def src(nb, i):
    return "".join(json.load(open(HERE / nb))["cells"][i]["source"])


def authors_function(name, nb, idx, returns, replace=()):
    """The authors' cells `idx` of working copy `nb`, verbatim, as the body of `def name(OUT)`."""
    body = "\n\n".join(src(nb, i) for i in idx)
    for old, new in replace:
        assert old in body, (nb, old)
        body = body.replace(old, new)
    head = (f"# CellPaintMONO: the authors' code, cells {list(idx)} of {nb} (our working copy: the authors'\n"
            f"# notebook with only paths changed), verbatim, indented into a function so that it runs once\n"
            f"# per series. OUT = the series' folder (output/ holds its tables).\n")
    return head + f"def {name}(OUT):\n" + textwrap.indent(body, "    ") + f"\n    return {returns}\n"


SERIES_MD = '''
**Series** (colours from the 2026_10_27 figure style), batch `2020_11_04_CPJUMP1`, the 40 primary
plates (20 per cell line):

| Series | Profiles |
|---|---|
| Original (full), green | the published `*_normalized_feature_select_negcon_batch` profiles: all 384 wells, 9 fields per well, 904 features (one feature selection over all 51 plates of the batch) |
| Original (full), subset wells, dark green | the same published profiles, only the wells of the subset design (like-for-like check: same plates, wells and negative controls as the subsets) |
| Original (subset), orange | our PROFILING step on the raw images of the subset: fields 3 and 7 of 9, 8 negative-control wells per plate |
| MicroSplit (subset), blue | the same on the MicroSplit `mmse` predictions of the same fields |

Designs: `gene_subset` (per cell line 11 compounds, 10 CRISPR guides, 5 ORFs: every reagent of
ATM, GPR119, LPAR1, PNLIP, VEGFA) and `random_wells` (13 compounds, 12 guides, 6 ORFs, chosen at
random). The subsets were profiled with the authors' recipe settings
(`configs/profiling/cpg0000/cpg0000.yml`, pycytominer 36241269): per-well mean, annotate,
`mad_robustize` to the plate's negative controls, feature selection over all subset plates of the
design together (as the authors did over their whole batch).

**Feature list of the analyses** (deviation D-00-1 in `docs/downstream_deviations.md`, 2026-12-16):
Original (full) reads the published 904 features unchanged. Original (full), subset wells,
Original (subset) and MicroSplit (subset) all read **one shared list**: the published features that
both subsets measure and that are finite in every subset well (598; brightfield and the two extra
z-planes are not imaged in the subsets), from the subsets' `normalized_negcon` profiles. Before, each
subset used its own feature selection (`gene_subset`: 1,270 vs 1,393 features, 985 shared;
`random_wells`: 1,291 vs 1,101, 850 shared), so the two subsets were not compared on the same
features. The subsets' own selection is still in their `*_feature_select_negcon_batch` files and is
compared in `2.generate-map-figure_3way.ipynb`.
'''

SETUP = '''
import warnings
import pandas as pd
import utils
import plotly.express as px
import numpy as np

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# CellPaintMONO: three-way helpers (series loaders, seeded copairs null, tables, figures)
import time
import plotly.io as pio
import three_way_cpg0000 as tw
from cellpaintmono.plotting import figure_style as ns
REPO = str(tw.AUTHORS)
pio.renderers.default = "notebook_connected+plotly_mimetype"  # html for viewing, JSON kept for export
pd.set_option("display.max_rows", 400, "display.max_colwidth", 90, "display.width", 200)
'''

MAP_RETURNS = ("replicability_map_df, replicability_fr_df, matching_map_df, matching_fr_df, "
               "gene_compound_matching_map_df, gene_compound_matching_fr_df")


# ---------------------------------------------------------------- 1.0


def calc_map_notebook():
    return [
        md('''
# cpg0000 — mAP for every series (`1.0.calculate-map-cp`, three-way)

The authors' `benchmark/1.0.calculate-map-cp.ipynb` (Chandrasekaran et al. 2024), run once per
series instead of once. It computes, per cell line × time point × perturbation type:
replicate retrieval (Fig 4a: mAP of each reagent's replicate wells against the same plate's
negative controls, p values from 100,000 random rankings, BH correction, fraction retrieved at
q < 0.05), sister matching (Fig 4b) and compound–gene matching (Fig 4c) among the reagents that
pass replicate retrieval. Figures: `2.generate-map-figure_3way.ipynb`.

Changes (all outside the authors' cells):
1. **which profiles are read**: `utils.load_data` is pointed at one series at a time;
2. **the seed**: the authors' copairs draws the random rankings with no seed, so every run gives
   other p values. Here the seed is fixed (0) and the same for every series; the spread over
   seeds 0–9 is computed in section 4;
3. **empty matching steps are skipped** instead of stopping the loop: in the subsets some
   matching steps have no pair at all (listed in section 5); the authors' loop would stop at the
   first one and lose the later groups. Steps with pairs run unchanged.
4. **the feature list** of every series except Original (full): the shared published list (see
   below), not each subset's own selection.
'''),
        md(SERIES_MD),
        code(SETUP),
        code(authors_function("calculate_map_cp", "1.0.calculate-map-cp.ipynb", [4, 6, 21], MAP_RETURNS)),
        md('''
## 1. Inputs

Plates, wells and features each run reads, per design. "design wells missing" = wells of the
design that have no profile in that series (no cell left after the excluded fields).
'''),
        code('''
for design in tw.DESIGNS:
    print(design)
    display(tw.inputs_summary(design))
'''),
        md('''
## 2. Original (full), all wells (seed 0)

About 11 minutes. The replicate-retrieval inputs are recorded, so that step can be repeated
with seeds 1–9 in section 4 without the slow matching steps.
'''),
        code('''
results, skipped, full_calls = {}, [], []
t0 = time.time()
with tw.use_run(utils, tw.FULL, None), tw.seeded_nulls(tw.MAIN_SEED), tw.record_replicability_calls(utils, full_calls):
    results[tw.FULL] = calculate_map_cp(str(tw.out_dir(tw.FULL)))
print(f"Original (full): {time.time() - t0:.0f} s; outputs in {tw.out_dir(tw.FULL)}/output")
print(results[tw.FULL][1][["Description", "fr"]].to_markdown(index=False))
'''),
        md('''
## 3. The subset runs, seeds 0–9

For each design: Original (full) restricted to the subset wells, Original (subset), MicroSplit
(subset), each with seeds 0–9 (about 20 s per run). Seed 0 is the main result (written to
`three_way/<design>/<series>/output/`); seeds 1–9 go to `seed_<n>/` and are used only for the
spread. Only seed 0 prints its progress.
'''),
        code('''
for design in tw.DESIGNS:
    for run in tw.RUNS[1:]:
        t0 = time.time()
        for seed in tw.SEEDS:
            log = []
            with tw.use_run(utils, run, design), tw.seeded_nulls(seed), tw.skip_empty_matching(utils, log):
                if seed == tw.MAIN_SEED:
                    print(f"=== {design}: {tw.label(run)}")
                    results[(design, run)] = calculate_map_cp(str(tw.out_dir(run, design, seed)))
                else:
                    with tw.quiet():
                        calculate_map_cp(str(tw.out_dir(run, design, seed)))
            if seed == tw.MAIN_SEED:
                skipped += [dict(entry, design=design, run=tw.label(run)) for entry in log]
        print(f"{design} {tw.label(run)}: 10 seeds in {time.time() - t0:.0f} s")
'''),
        md('''
## 4. Spread over seeds 0–9

Fraction of reagents retrieved (q < 0.05) per group with seed 0 and the lowest–highest value over
seeds 0–9. The mAP itself does not depend on the seed; only the p values do, and through them
which reagents count as retrieved (and which enter the matching steps). For Original (full) only
replicate retrieval is repeated (the matching steps take ~10 min per seed); for the other runs the
whole chain is repeated.
'''),
        code('''
with tw.quiet():
    full_spread = tw.replicability_spread_from_calls(utils, full_calls)
for design in tw.DESIGNS:
    spread = pd.concat([full_spread.assign(run=tw.FULL),
                        tw.seed_tables("cellprofiler_replicability_fr", design)], ignore_index=True)
    spread.to_csv(tw.THREE_WAY / design / "seed_spread_replicability_fr.csv", index=False)
    for name in ["cellprofiler_matching_fr", "cellprofiler_gene_compound_matching_fr"]:
        t = tw.seed_tables(name, design)
        if len(t):
            t.to_csv(tw.THREE_WAY / design / f"seed_spread_{name.split('cellprofiler_')[1]}.csv", index=False)
    seed0 = pd.concat([tw.read_tables("cellprofiler_replicability_fr", design)], ignore_index=True)
    print(f"=== {design}: replicate retrieval, % of reagents retrieved")
    display(tw.fraction_table(seed0, ["Cell", "time", "Modality"], spread))
'''),
        md('''
## 5. Matching steps with no pair (skipped)

Each row is one step of the authors' loop that had no positive pair in that series (e.g. no two
replicable compounds with the same target), so it adds nothing to the tables. In Original (full)
no step is skipped.
'''),
        code('''
skipped_df = pd.DataFrame(skipped)
skipped_df.to_csv(tw.THREE_WAY / "skipped_matching_steps.csv", index=False)
display(skipped_df.groupby(["design", "run"]).size().rename("steps skipped").to_frame())
skipped_df
'''),
    ]


# ---------------------------------------------------------------- 1.1 / 1.2


def orf_notebook():
    return [
        md('''
# cpg0000 — ORF replicates in the same or in different well positions (`1.1`, `1.2`, three-way)

The authors' `benchmark/1.1.calculate-map-cp-orf-same.ipynb` and
`1.2.calculate-map-cp-orf-different.ipynb` (Extended Data Fig. 1), run once per series for the
`gene_subset` design (5 ORFs per cell line: ATM, GPR119, LPAR1, PNLIP, VEGFA, plus control ORFs
on the plates). Same changes as in `1.0.calculate-map-cp_3way.ipynb`: which profiles are read,
their feature list, and the copairs seed (0, the same for every series; spread over seeds 0–9 below). The figure is
in `2.generate-map-figure_3way.ipynb`.

With a handful of ORFs this is a category (b) result: it runs, but the numbers rest on very few
reagents.
'''),
        md(SERIES_MD),
        code(SETUP),
        code(authors_function("orf_same", "1.1.calculate-map-cp-orf-same.ipynb", [4, 6, 13],
                              "replicability_map_df, replicability_fr_df")),
        code(authors_function("orf_different", "1.2.calculate-map-cp-orf-different.ipynb", [4, 6, 13],
                              "replicability_map_df, replicability_fr_df")),
        code('''
design = "gene_subset"
calls = {}
for run in tw.RUNS:
    for name, function in [("same", orf_same), ("different", orf_different)]:
        calls[(run, name)] = []
        print(f"=== {tw.label(run)}: ORF {name} well position")
        with tw.use_run(utils, run, design), tw.seeded_nulls(tw.MAIN_SEED), \\
                tw.record_replicability_calls(utils, calls[(run, name)]):
            _, fr = function(str(tw.out_dir(run, design)))
        print(fr[["Description", "fr"]].to_markdown(index=False))
'''),
        md('''
## Spread over seeds 0–9

Fraction of ORFs retrieved (q < 0.05) with seed 0 and the lowest–highest over seeds 0–9.
'''),
        code('''
rows = []
for (run, name), c in calls.items():
    with tw.quiet():
        rows.append(tw.replicability_spread_from_calls(utils, c).assign(run=run, position=name))
spread = pd.concat(rows, ignore_index=True)
spread.to_csv(tw.THREE_WAY / design / "seed_spread_orf_position_fr.csv", index=False)
for name in ["same", "different"]:
    seed0 = tw.read_tables(f"cellprofiler_replicability_orf_{name}_fr", design)
    print(f"ORF replicates in {name} well positions, % retrieved")
    display(tw.fraction_table(seed0, ["Cell", "time"], spread.query("position==@name")))
'''),
    ]


# ---------------------------------------------------------------- 4 (Fig 5)


SIM_RETURNS = "matching_df, threshold_percent, orf_crispr_matching_df, threshold_percent_orf_crispr"


def similarities_notebook():
    return [
        md('''
# cpg0000 — Compound vs gene similarity (Fig 5a, 5b), three-way, `gene_subset`

The authors' `benchmark/4.visualize-similarities.ipynb`, run once per series, for the
`gene_subset` design only: it holds every reagent of five genes (ATM, GPR119, LPAR1, PNLIP,
VEGFA), so compounds and the CRISPR guides / ORFs of their target genes are both present. In
`random_wells` there are almost no such pairs (category (c)).

What it computes: a consensus profile (median over replicate wells) per compound and per gene,
the cosine similarity of every compound to every gene's CRISPR and ORF profile, and how many
compound–target pairs lie beyond the 5th / 95th percentile of the pairs with different targets
(the null). Fig 5a: the same for ORF vs CRISPR of the same gene. No randomness: no seed needed.

Changes: which profiles are read (one series at a time) and their feature list (see Series
below); the figures are redrawn with the series side by side. The authors' figure cells are not run (they draw one series).
'''),
        md(SERIES_MD),
        code(SETUP + '''
import scipy.stats as stats
'''),
        code(src("4.visualize-similarities.ipynb", 2)),
        code(authors_function("visualize_similarities", "4.visualize-similarities.ipynb",
                              [5, 6, 7, 8, 10, 12, 14, 16, 20, 21, 23, 25, 27, 29, 31, 35, 36, 37], SIM_RETURNS)),
        code('''
design = "gene_subset"
sim = {}
for run in tw.RUNS:
    print(f"\\n=================== {tw.label(run)}")
    with tw.use_run(utils, run, design):
        sim[run] = visualize_similarities(str(tw.out_dir(run, design)))
'''),
        md('''
## Pairs per series

Number of compound–target pairs ("Same") and of null pairs ("Different") per cell line and
genetic perturbation type.
'''),
        code('''
pairs = pd.concat([s[0].assign(run=r) for r, s in sim.items()], ignore_index=True)
pairs["run"] = pd.Categorical(pairs["run"], tw.RUNS, ordered=True)
pairs.pivot_table(index=["Cell", "Genetic_Perturbation", "Gene_Target"], columns="run", values="cosine_sim",
                  aggfunc="size", observed=True).rename(columns=tw.label)
'''),
        md('''
## Fig 5b, three-way

Cosine similarity of each compound to the CRISPR guide (top) or ORF (bottom) of its target gene,
per cell line. Dotted ticks: 5th and 95th percentile of that series' null (compound vs genes it
does not target). Points beyond them count as "matching" (negatively or positively).
'''),
        code('''
same = pairs.query("Gene_Target=='Same'")
thr = pd.concat([s[1].assign(run=r) for r, s in sim.items()], ignore_index=True).rename(
    columns={"cell": "Cell", "genetic_perturbation": "Genetic_Perturbation"})
fig5b = tw.violin_figure(same, "cosine_sim", "Genetic_Perturbation", ["CRISPR", "ORF"], "Cell", ["A549", "U2OS"],
                         "Compound–genetic perturbation similarity (Fig 5b), gene_subset", "Cosine similarity",
                         thresholds=thr, runs=tw.RUNS, height_mm=120, width_mm=180)
fig5b.show()
'''),
        md('''
### Percent of compound–target pairs beyond the null thresholds

`% <= 5th` and `% >= 95th`: share of compound–target pairs at or below the null's 5th percentile
/ at or above its 95th; `n` = pairs; Fisher's exact test as in the authors' notebook
(Supplementary Table 4). "Original (full), subset compounds" = the Original (full) pairs of only
the subset's compounds, with the Original (full) null (all compounds).
'''),
        code('''
def percent_table(thr, extra=None):
    t = thr.assign(pct_low=lambda d: (100 * d.percent_fifth_percentile).round(1),
                   pct_high=lambda d: (100 * d.percent_ninetyfifth_percentile).round(1))
    keys = [k for k in ["Cell", "Genetic_Perturbation"] if k in t.columns]
    cols = ["pct_low", "pct_high", "n", "fishers_exact_pvalue"]
    if extra is not None:
        t = pd.concat([t, extra], ignore_index=True)
    w = t.pivot_table(index=keys, columns="run", values=cols, observed=True, sort=False)
    w = w.rename(columns={"pct_low": "% <= 5th", "pct_high": "% >= 95th", "fishers_exact_pvalue": "Fisher p"}, level=0)
    w = w.rename(columns=lambda c: tw.RUN_LABELS.get(c, c), level=1).stack(0)  # one row per measure
    order = [tw.label(r) for r in tw.RUNS] + [c for c in w.columns if c not in tw.RUN_LABELS.values()]
    return w[[c for c in order if c in w.columns]].applymap(lambda v: f"{v:.3g}" if pd.notna(v) else "")

def subset_compound_rows(thr_full, pairs_full, cell_key="Cell", gp_key="Genetic_Perturbation"):
    """Original (full) pairs restricted to the subset's compounds, against the full null thresholds."""
    keep = tw.subset_samples(design)
    rows = []
    for _, t in thr_full.iterrows():
        q = pairs_full[(pairs_full["Cell"] == t[cell_key]) & (pairs_full["Gene_Target"] == "Same")]
        if gp_key in t:
            q = q[q["Genetic_Perturbation"] == t[gp_key]]
        q = q[q["Metadata_broad_sample"].isin(keep)]
        if len(q) == 0:
            continue
        lo, hi = (q.cosine_sim <= t.fifth_percentile).sum(), (q.cosine_sim >= t.ninetyfifth_percentile).sum()
        fisher = stats.fisher_exact([[len(q) - lo, lo], [len(q) - hi, hi]])[1]
        rows.append({**{k: t[k] for k in [cell_key, gp_key] if k in t}, "run": "Original (full), subset compounds",
                     "pct_low": round(100 * lo / len(q), 1), "pct_high": round(100 * hi / len(q), 1),
                     "n": len(q), "fishers_exact_pvalue": fisher})
    return pd.DataFrame(rows)

extra5b = subset_compound_rows(thr.query("run==@tw.FULL"), pairs.query("run==@tw.FULL"))
table5b = percent_table(thr, extra5b)
table5b.to_csv(tw.THREE_WAY / design / "fig5b_percentages.csv")
table5b
'''),
        md('''
**What Fig 5b shows, in plain words.** Each point is one compound paired with the CRISPR guide or
ORF of the gene it is meant to hit. If compounds really copy their target's knock-out or
over-expression, more of these pairs than chance should sit beyond the dotted lines (chance: 5 %
on each side). In the full data they do, mostly on the positive side: 8–10 % of the 1,864 pairs
per panel lie above the 95th percentile and 4 % below the 5th (Fisher p < 1e-6 in all four panels,
as in the paper).

Our subset holds 44 such pairs per panel (one pair = 2.3 %), so single pairs move these numbers.
All three subset series use the same 598 features (D-00-1, updated 2026-12-16).

- **Same wells, full images** (Original (full), subset wells): the positive lean is there and even
  stronger for CRISPR: A549 22.7 % above vs 0 % below (p = 0.001), U2OS 15.9 % vs 2.3 % (p = 0.06);
  ORF 13.6 % vs 6.8 % (A549) and 11.4 % vs 2.3 % (U2OS), not significant.
- **Original (subset)**: a weaker lean remains: CRISPR A549 11.4 % above vs 2.3 % below, U2OS
  6.8 % vs 0 % (p = 0.20 and 0.24); ORF 6.8 % vs 2.3 % and 2.3 % vs 2.3 %.
- **MicroSplit (subset)**: mixed: CRISPR A549 2.3 % above vs 6.8 % below (no lean), U2OS 13.6 % vs
  4.5 % (a lean, p = 0.27); ORF 2.3 % vs 11.4 % and 2.3 % vs 0 %.

So the same 44 pairs show the paper's effect with the full 9 fields and a weaker version in both
subsets, in different panels (Original (subset) A549, MicroSplit (subset) U2OS). None of the subset
numbers differs from chance on its own, so this is a hint, not a result.
'''),
        md('''
## Fig 5a, three-way

Cosine similarity between the ORF and the CRISPR consensus profile of the same gene, per cell line
(time points pooled, as in the paper). Note, from the authors' code (left unchanged): the
thresholds and percentages they draw on Fig 5a (`threshold_percent_orf_crispr`) are computed from
`matching_df`, i.e. from the compound–gene pairs of Fig 5b, not from the ORF–CRISPR pairs. The
ticks below are therefore the same per-cell-line numbers the authors draw.
'''),
        code('''
oc = pd.concat([s[2].assign(run=r) for r, s in sim.items()], ignore_index=True)
oc["run"] = pd.Categorical(oc["run"], tw.RUNS, ordered=True)
oc = oc.query("Gene_Target=='Same'").assign(panel="ORF vs CRISPR")
thr_oc = pd.concat([s[3].assign(run=r) for r, s in sim.items()], ignore_index=True).rename(columns={"cell": "Cell"})
fig5a = tw.violin_figure(oc, "cosine_sim", "panel", ["ORF vs CRISPR"], "Cell", ["A549", "U2OS"],
                         "ORF–CRISPR similarity (Fig 5a), gene_subset", "Cosine similarity",
                         thresholds=thr_oc.assign(panel="ORF vs CRISPR"), runs=tw.RUNS, height_mm=80, width_mm=180)
fig5a.show()
print("ORF–CRISPR pairs of the same gene per series and cell line:")
display(oc.pivot_table(index="Cell", columns="run", values="cosine_sim", aggfunc=["size", "median"], observed=True)
        .rename(columns=tw.label, level=1).round(3))
display(percent_table(thr_oc))
'''),
        md('''
**What Fig 5a shows, in plain words.** Each point compares the ORF (more of the gene) with the
CRISPR guide (less of the gene) of the same gene. The paper finds them mostly unrelated, with a
slight positive tilt. Median cosine similarity, A549 / U2OS: Original (full) 0.05 / 0.09 over 640
pairs each; on our 20 pairs per cell line: Original (full), subset wells -0.04 / 0.09, Original
(subset) 0.13 / 0.18, MicroSplit (subset) 0.18 / 0.11. All are close to zero, as in the paper; the
differences between series are within what 20 pairs can show. The percentages in the last table
are the authors' Fig 5a numbers, which (in their code) come from the compound–gene pairs of
Fig 5b, see the note above.
Fig 5b, see the note above.
'''),
    ]


# ---------------------------------------------------------------- 2 (figures)


def figure_notebook():
    return [
        md('''
# cpg0000 — mAP figures (Fig 4a, 4b, 4c, Extended Data Fig 1), three-way

The authors' `benchmark/2.generate-map-figure.ipynb` on the tables of every series (made by
`1.0.calculate-map-cp_3way.ipynb` and `1.1-1.2.calculate-map-cp-orf_3way.ipynb`; run those
first). The authors' table cells run unchanged per series; the figures are redrawn with the series
side by side (in the paper the box colour is the well position; here it is the series, and the
well position is noted per panel). Before the figures: the feature-selection check and the cell
counts.

Fig 4a is shown for both designs. Fig 4b, 4c and Extended Data Fig 1 only for `gene_subset`; in
`random_wells` no pair of reagents shares a target among the retrieved ones (see
`1.0.calculate-map-cp_3way.ipynb`, section 5).
'''),
        md(SERIES_MD),
        code(SETUP + '''
from cellpaintmono.plotting.three_way import SERIES_ORDER
'''),
        code(src("2.generate-map-figure.ipynb", 1)),
        code(authors_function("figure_4a_table", "2.generate-map-figure.ipynb", [3], "cp_replicability_df")),
        code(authors_function("figure_4bc_tables", "2.generate-map-figure.ipynb", [6, 8], "cp_matching_df, cp_gene_compound_df")),
        code(authors_function("extended_data_1_table", "2.generate-map-figure.ipynb", [3, 11], "orf_df")),
        md('''
## 1. Feature-selection check

Each series ran the authors' feature selection on its own data: Original (full) once over all 51
plates of the batch (904 features); each subset series over all 40 subset plates of its design.
Counts below are within the features both subsets measure at all (3,513); the published
features outside that set (brightfield and the two extra z-planes `HighZBF`/`LowZBF`, which our
CellProfiler run does not image) are counted separately.

Rules (pycytominer 36241269, each rule sees every feature, so one feature can be listed under
several): `variance_threshold` (almost no variation), `correlation_threshold` (near-copy of
another feature, Pearson r > 0.9; one feature of each correlated group is kept, so a small change
in the data can swap which one), `drop_na_columns` (missing values), `blocklist` (fixed list of
unreliable features).
'''),
        code('''
fs = {}
for design in tw.DESIGNS:
    fs[design] = tw.feature_selection_tables(design)
    fs[design].features.to_csv(tw.THREE_WAY / design / "feature_selection_differences.csv", index=False)
    print(design, "- same features on every plate:",
          {tw.label(r): tw.same_features_on_all_plates(r, design) for r in (tw.SUBSET, tw.PREDICTED)})
counts = pd.concat({d: r.counts.set_index("comparison")["n_features"] for d, r in fs.items()}, axis=1)
counts
'''),
        md('''
**In plain words.** Each series picks its own features (the authors' rule: drop features that
barely vary, that copy another one, or that have missing values). Of the 3,513 features both
subsets measure, `gene_subset` keeps 1,270 (Original (subset)) and 1,393 (MicroSplit (subset)),
985 of them in both; `random_wells` keeps 1,291 and 1,101, 850 in both. Nearly every difference
comes from the "copy of another feature" rule, which keeps one feature out of each group of
near-copies, so a small change in the data swaps which one survives (tables below). The
published data keep 904 features; 302 of them come from brightfield or the two extra focus planes,
which our runs do not image, leaving 602 we could have kept; of those the subsets keep 446–519.

**The analyses below do not use these own lists** (deviation D-00-1, 2026-12-16): Fig 4 and 5 read
all three subset series (Original (full), subset wells; Original (subset); MicroSplit (subset)) on
one list, the 598 published features both subsets measure with a finite value in every well, so
that the two subsets are compared on the same features. Original (full) keeps the 904 published
features. This table only shows how far the two subsets' own selections would have diverged.
'''),
        code('''
for design, r in fs.items():
    f = r.features
    print(f"\\n=== {design}: {len(f)} features not kept by all three series; "
          f"{len(r.outside_measurable)} published features are not measured in the subsets")
    display(r.outside_measurable.groupby(["channel", "compartment"]).size().unstack(fill_value=0))
    pair = f[f["kept_original_subset"] != f["kept_microsplit_predicted_subset"]]
    print(f"Kept by only one of the two subset series ({len(pair)}), by rule that removed it in the other:")
    rule = np.where(pair["kept_original_subset"], pair["removed_by_microsplit_predicted_subset"],
                    pair["removed_by_original_subset"])
    display(pair.assign(removed_in_other=rule, kept_in=np.where(pair["kept_original_subset"], "Original (subset)", "MicroSplit (subset)"))
            .groupby(["kept_in", "removed_in_other"]).size().rename("features").to_frame())
'''),
        md('''
### Exact names: features kept by only one subset series

All differing features (also those vs Original (full)) are in
`three_way/<design>/feature_selection_differences.csv`.
'''),
        code('''
for design, r in fs.items():
    f = r.features
    pair = f[f["kept_original_subset"] != f["kept_microsplit_predicted_subset"]]
    print(f"=== {design}")
    display(pair[["feature", "compartment", "category", "channel", "kept_original_full", "kept_original_subset",
                  "kept_microsplit_predicted_subset", "removed_by_original_subset",
                  "removed_by_microsplit_predicted_subset"]].reset_index(drop=True))
'''),
        md('''
## 2. Cells per well

The subsets image 2 of the 9 fields per well, so their wells hold about 2/9 of the cells. Below:
median cells per well as measured, and scaled to a whole well (× 9/2, plan decision D3). The
published profiles have no cell count; for one plate (BR00116991, A549 compounds, whose
published per-cell data we have) the published count is shown for all 9 fields and for fields 3
and 7 only, which tests how well "× 9/2" stands in for the whole well.
'''),
        code('''
for design in tw.DESIGNS:
    c = tw.subset_cell_counts(design)
    t = c.groupby(["Cell", "Modality", "series"])[["cells", "cells_scaled"]].median().unstack("series")
    t = t.rename(columns={"cells": "median cells per well (measured)", "cells_scaled": "scaled x 9/2"}, level=0)
    print(f"=== {design}")
    display(t.rename(columns=tw.label, level=1).round(0))
check = tw.backend_check("gene_subset")
print("BR00116991 (A549 compounds, gene_subset wells), cells per well:")
display(check.round(0))
display(check.drop(columns=["Metadata_Well", "n_fields"]).median().round(0).to_frame("median over these wells"))
'''),
        md('''
**In plain words.** With 2 of 9 fields per well, a subset well holds about 190–290 cells (median
per plate type), and MicroSplit finds the same number of cells as the raw images to within 1–3 %
(e.g. A549 compound plates 273 vs 272 in `gene_subset`). Scaled × 9/2, that is 860–1,300 cells per
well. The check on BR00116991 shows that this scaling undershoots: the whole well has a median of
1,470 cells, fields 3 and 7 hold 261 of them (our runs: 261 raw, 260 MicroSplit, so our cell
finding matches the authors'), and 261 × 9/2 = 1,174, i.e. fields 3 and 7 have about 20 % fewer
cells than the average field of the well.
'''),
        md('''
## 3. Fig 4a, three-way: retrieve replicates of the same sample

The authors' table cell runs once per series; boxes = mAP of each reagent (compound, CRISPR
guide, ORF), per cell line (columns) and time point (rows). In the paper compound and CRISPR
replicates sit in the same well position on every plate, ORF replicates in different positions.
'''),
        code('''
fig4a_tables = {}
for design in tw.DESIGNS:
    frames = []
    for run in tw.RUNS:
        frames.append(figure_4a_table(str(tw.out_dir(run, design))).assign(run=run))
    df = pd.concat(frames, ignore_index=True)
    df["run"] = pd.Categorical(df["run"], tw.RUNS, ordered=True)
    fig4a_tables[design] = df
    fig = tw.box_figure(df, "mean_average_precision", "Modality", ["Compound", "CRISPR", "ORF"], "time", ["short", "long"],
                        "Cell", ["A549", "U2OS"], f"Retrieve replicates of the same sample (Fig 4a), {design}", "mAP")
    fig.show()
'''),
        md('''
### Fraction retrieved and median mAP

Per group and series: number of reagents, median mAP, % of reagents with q < 0.05 (seed 0) and
the lowest–highest % over seeds 0–9. "Original (full), subset reagents" = the Original (full) run
(all wells, all negative controls), reading only the subset's reagents. Note that mAP is not
comparable between runs with different numbers of negative controls: with 8 negative-control
wells per plate (subset wells and both subsets) a replicate needs to beat fewer wells than with
64 (full plates), so mAP is higher; compare the subsets with "Original (full), subset wells".
'''),
        code('''
for design in tw.DESIGNS:
    spread = pd.read_csv(tw.THREE_WAY / design / "seed_spread_replicability_fr.csv").replace(
        {"compound": "Compound", "crispr": "CRISPR", "orf": "ORF"})
    table = tw.summary_long(fig4a_tables[design], ["Cell", "time", "Modality"], design, spread=spread)
    table.to_csv(tw.THREE_WAY / design / "fig4a_table.csv")
    print(f"=== {design}")
    display(table)
'''),
        md('''
### Overall, per design

All groups together (12 per design): mean of the 12 fractions retrieved and the median mAP over
all reagents, per series.
'''),
        code('''
rows = []
for design in tw.DESIGNS:
    df = pd.concat([fig4a_tables[design],
                    tw.restrict_to_subset_reagents(fig4a_tables[design], design).query("run==@tw.RESTRICTED")])
    df["run"] = pd.Categorical(df["run"].astype(str), tw.SUMMARY_ORDER, ordered=True)
    for run, d in df.groupby("run", observed=True):
        rows.append({"design": design, "series": tw.SUMMARY_LABELS[str(run)],
                     "mean % retrieved over groups": round(100 * d.groupby(["Cell", "time", "Modality"])["above_q_threshold"].mean().mean(), 1),
                     "median mAP": round(d["mean_average_precision"].median(), 3), "n reagents": len(d)})
overall = pd.DataFrame(rows)
overall.to_csv(tw.THREE_WAY / "fig4a_overall.csv", index=False)
overall
'''),
        md('''
**What Fig 4a shows, in plain words.** For each reagent the question is: are its replicate wells
more alike than the plate's negative-control wells? "% retrieved" is the share of reagents for
which the answer is a clear yes (q < 0.05).

- **Full data, all reagents** (as in the paper): 53 % on average over the 12 groups (compounds
  66–95 %, CRISPR 47–68 %, ORF 4–37 %), with a spread over seeds 0–9 of at most 2.6 points per group.
- **Same wells, full images** (Original (full), subset wells; the fair reference for the subsets):
  51 % in `gene_subset` and 65 % in `random_wells`.
- **Original (subset)**: 18 % and 25 %.
- **MicroSplit (subset)**: 17 % and 16 %.

All three subset series use the same 598 published features (D-00-1, 2026-12-16; before, each
subset used its own selection: 15 % / 22 % and 13 % / 15 %). So with the same wells and the same 8
negative controls per plate, going from the 9 published fields to our 2 raw fields (and our
CellProfiler run) loses most of the signal: from about half of the reagents to about one in five.
MicroSplit loses a little more on top (0.7 and 8.2 points), much less than the first step. In each
group one reagent is worth 9–20 points, so differences of one or two reagents between the two
subsets are within noise; the seed changes the subsets' numbers by at most one reagent. Median mAP
tells the same story (subset wells 0.82 / 0.87, Original (subset) 0.59 / 0.53, MicroSplit (subset)
0.49 / 0.52). ORFs are hard to retrieve in every series, as in the paper.
retrieve in every series, as in the paper.
'''),
        md('''
## 4. Fig 4b and 4c, three-way (`gene_subset`)

Fig 4b: retrieve a sister reagent with the same target among reagents of the same type
(compounds; CRISPR guides of the same gene). Fig 4c: retrieve the genetic perturbation of a
compound's target. Only reagents that passed replicate retrieval enter, so in the subsets
these boxes hold a handful of points (category (b)).
'''),
        code('''
design = "gene_subset"
b, c = [], []
for run in tw.RUNS:
    try:
        m, g = figure_4bc_tables(str(tw.out_dir(run, design)))
    except (KeyError, AttributeError) as err:  # the matching table of this run is empty
        print(f"{tw.label(run)}: no sister / compound–gene matching result ({err!r})")
        continue
    b.append(m.assign(run=run)); c.append(g.assign(run=run))
b, c = pd.concat(b, ignore_index=True), pd.concat(c, ignore_index=True)
for t in (b, c):
    t["run"] = pd.Categorical(t["run"], tw.RUNS, ordered=True)
fig4b = tw.box_figure(b, "mean_average_precision", "Modality", ["Compound", "CRISPR"], "time", ["short", "long"],
                      "Cell", ["A549", "U2OS"], "Retrieve sister with the same target, same perturbation type (Fig 4b), gene_subset", "mAP")
fig4b.show()
c["Modality2"] = c["Modality2"].replace({"crispr_short": "CRISPR short", "crispr_long": "CRISPR long",
                                         "orf_short": "ORF short", "orf_long": "ORF long"})
fig4c = tw.box_figure(c, "mean_average_precision", "Modality2", ["CRISPR short", "CRISPR long", "ORF short", "ORF long"],
                      "Modality1", ["compound_short", "compound_long"], "Cell", ["A549", "U2OS"],
                      "Retrieve sister with the same target, different perturbation type (Fig 4c), gene_subset", "mAP",
                      height_mm=120)
fig4c.show()
'''),
        md('''
**In plain words.** Fig 4b and 4c ask whether different reagents with the same target look alike.
In the full data this is rare (paper: 5–25 % of compounds, 7–17 % of CRISPR guides; compound to
gene 0–8 %). Only reagents that passed replicate retrieval enter, so in the subsets almost nothing
is left: Original (subset) has target genes in 2 of the 8 Fig 4b groups (1 and 4 genes) and
MicroSplit (subset) in 2 groups (1 and 3 genes); Fig 4c has 1–3 genes per series in a few panels,
none retrieved. On the same wells with the full images (Original (full), subset wells) 3–4 genes per
group remain. These panels cannot tell the series apart; they show that the subsets are too small
for this question.
question.
'''),
        code('''
for name, t, keys in [("Fig 4b", b, ["Cell", "time", "Modality"]), ("Fig 4c", c, ["Cell", "Modality1", "Modality2"])]:
    print(name, "(rows = target genes; 'subset reagents' = the subset's genes)")
    display(tw.summary_long(t, keys, design, column="Metadata_matching_target"))
'''),
        code('''
for name in ["matching_fr", "gene_compound_matching_fr"]:
    path = tw.THREE_WAY / design / f"seed_spread_{name}.csv"
    if path.exists():
        s = pd.read_csv(path)
        print(f"{name}: % retrieved over seeds 0-9 (min-max), runs with a result")
        display(s.groupby(["Description", "run"])["fr"].agg(["min", "max"]).mul(100).round(1).unstack("run")
                .rename(columns=tw.label, level=1))
'''),
        md('''
## 5. Extended Data Fig 1, three-way (`gene_subset`)

ORF replicates: only those in the same well position ("Same"), all ("Same/Different", the Fig 4a
ORF boxes) and only those in different positions ("Different").
'''),
        code('''
frames = []
for run in tw.RUNS:
    frames.append(extended_data_1_table(str(tw.out_dir(run, design))).assign(run=run))
orf = pd.concat(frames, ignore_index=True)
orf["run"] = pd.Categorical(orf["run"], tw.RUNS, ordered=True)
orf["position"] = orf["Modality"].map({"ORF_same": "Same", "ORF_same_different": "Same/Different", "ORF_different": "Different"})
fig_ed1 = tw.box_figure(orf, "mean_average_precision", "position", ["Same", "Same/Different", "Different"], "time",
                        ["short", "long"], "Cell", ["A549", "U2OS"],
                        "ORF replicates by well position (Extended Data Fig 1), gene_subset", "mAP")
fig_ed1.show()
tw.summary_long(orf, ["Cell", "time", "position"], design)
'''),
        md('''
**In plain words.** ORF replicates sit in the same well position on every plate. The paper shows
that part of what makes them look alike is the position itself: retrieved when the replicates
share the position ("Same": 23–43 % in the full data) but rarely when only replicates in other
positions count ("Different": 2–24 %). With 5 ORFs (10 wells per group) the subsets show the same
direction on the same wells with full images ("Same" 40–60 %, "Different" 0–20 %). In the subsets
it is less clear: "Same" 0–40 % in both Original (subset) and MicroSplit (subset), "Different"
0–40 % (Original (subset)) and 0–20 % (MicroSplit (subset)). Per group one ORF is 10–20
points; seeds 0–9 do not change these numbers.
'''),
        md('''
## 6. Data points per box (the authors' `9.count-datapoints`)

Number of reagents behind each box, per series (Supplementary Table 2 lists these for the paper).
'''),
        code('''
counts = []
for design in tw.DESIGNS:
    for name, keys in [("cellprofiler_replicability_map", ["Modality", "time", "Cell"]),
                       ("cellprofiler_matching_map", ["Modality", "time", "Cell"]),
                       ("cellprofiler_gene_compound_matching_map", ["Modality1", "Modality2", "Cell"])]:
        t = tw.read_tables(name, design)
        if not set(keys) <= set(t.columns) or t[keys[0]].isna().all():
            continue
        t = t.dropna(subset=keys)
        counts.append(t.assign(Description=t[keys].astype(str).agg("_".join, axis=1), Type=name.split("cellprofiler_")[1], design=design)
                      .groupby(["design", "Type", "Description", "run"], observed=True).size())
pd.concat(counts).unstack("run").rename(columns=tw.label).fillna(0).astype(int)
'''),
    ]


# ---------------------------------------------------------------- 8 (Fig 2 UMAP)


UMAP_CELL8_OLD = '''umap_2d = UMAP(n_components=2, random_state=157)
projection_2d = umap_2d.fit_transform(X)'''
UMAP_CELL8_NEW = '''if umap_2d is None:  # CellPaintMONO: fit only on Original (full); random_state is a parameter (authors: 157)
    umap_2d = UMAP(n_components=2, random_state=random_state)
    projection_2d = umap_2d.fit_transform(X)
else:  # CellPaintMONO: the subsets are placed into the Original (full) map (plan decision D4)
    projection_2d = umap_2d.transform(X[umap_2d_columns])'''


def umap_notebook():
    cell8 = src("8.create-main-umap.ipynb", 8)
    assert UMAP_CELL8_OLD in cell8
    cell8 = cell8.replace(UMAP_CELL8_OLD, UMAP_CELL8_NEW)
    old_dict = '''        "Plate": plate_list,'''
    assert old_dict in cell8
    cell8 = cell8.replace(old_dict, old_dict + '''
        "Well": list(all_plates_df.Metadata_Well),  # CellPaintMONO: to compare the same well across series''')
    old_shuffle = "X_embedded_df = X_embedded_df.sample(frac=1)"
    assert old_shuffle in cell8
    cell8 = cell8.replace(old_shuffle, "X_embedded_df = X_embedded_df.sample(frac=1, random_state=0)  # CellPaintMONO: seeded (drawing order only)")
    embed = ("# CellPaintMONO: the authors' cell [8] of 8.create-main-umap.ipynb as a function; changed lines are marked.\n"
             "def embed(all_plates_df, umap_2d=None, umap_2d_columns=None, random_state=157):\n"
             + textwrap.indent(cell8, "    ") + "\n    return X_embedded_df, umap_2d, list(X.columns)\n")
    return [
        md('''
# cpg0000 — UMAP of the A549 plates (Fig 2), three-way

The authors' `benchmark/8.create-main-umap.ipynb`: UMAP of every compound and CRISPR well of the
A549 primary plates at the long time point, coloured by four highlighted target genes (CDC25A,
LPAR1, PLK1, AURKB, the genes with the largest compound–CRISPR cosine similarity in the full data).

Three-way, following plan decision D4: the map is **fitted on Original (full) only** and the two
subsets are **placed into that map** (`umap.transform`), so their points can be read against the
same layout. Changes, all marked in the code:

1. **Feature space.** A map can only place profiles that have the same features. The published
   profiles have 904 features; 302 of them come from brightfield or the two extra z-planes, which
   our subsets do not image, so the map uses the **602 published features both subsets measure**
   (for the subsets read from their `normalized_negcon` profiles, i.e. the same normalisation,
   before their own feature selection), minus the few that have an infinite value in a subset
   well (listed below; UMAP cannot place such a well). Fig 2 as published (904 features) is in the
   A3 working copy `8.create-main-umap.ipynb`.
2. **Highlighted targets** come from the Original (full) cosine list (written by
   `4.visualize-similarities_3way.ipynb`; identical to the authors'), for every series, so a
   colour means the same thing in each panel. Of the four genes only LPAR1 is in `gene_subset`.
3. **Random state:** the authors fix it (157); the spread over 0–9 is shown for the summary number.

Note (authors' code, unchanged): the `cosine_sim` column that sets the marker size has no
`Metadata_` prefix, so `utils.get_featuredata` also passes it to UMAP as one more feature (as in
the paper).

With ~25 perturbations per design this is a category (b) result: the map is the full data's; the
subsets add ~120–160 points each.
'''),
        md(SERIES_MD),
        code(SETUP + '''
from umap import UMAP
from cellpaintmono.plotting.three_way import SERIES_ORDER
'''),
        code(src("8.create-main-umap.ipynb", 1).replace("%matplotlib inline", "%matplotlib inline")),
        code(authors_function("umap_inputs", "8.create-main-umap.ipynb", [3, 4, 6, 7], "all_plates_df")),
        code(embed),
        md('''
## Inputs and the map

Original (full) is read once (it does not depend on the design) and the map fitted once; each
design's two subsets are then placed into it.
'''),
        code('''
features, left_out = tw.umap_features()
print(f"{len(features)} of the {len(tw.kept(tw.FULL, 'gene_subset'))} published features are used: measured in both "
      f"subsets and finite in every subset well. Left out for blank/infinite values (plates affected):")
display(left_out)
OUT_FULL = str(tw.out_dir(tw.FULL))  # Original (full) cosine list from 4.visualize-similarities_3way
plates = {}
with tw.use_run(utils, tw.FULL, None, features=features):
    plates[tw.FULL] = umap_inputs(OUT_FULL)
for design in tw.DESIGNS:
    for run in (tw.SUBSET, tw.PREDICTED):
        with tw.use_run(utils, run, design, features=features, subset_filetype="normalized_negcon.csv.gz"):
            plates[(design, run)] = umap_inputs(OUT_FULL)
{k if isinstance(k, str) else " / ".join(k): v.shape for k, v in plates.items()}
'''),
        code('''
embedded_full, umap_full, columns = embed(plates[tw.FULL])
embedded = {}
for design in tw.DESIGNS:
    embedded[design] = {tw.FULL: embedded_full}
    for run in (tw.SUBSET, tw.PREDICTED):
        embedded[design][run], _, _ = embed(plates[(design, run)], umap_full, columns)
palette = color_discrete_map_seaborn["Targets"]
for design in tw.DESIGNS:
    tw.umap_figure(embedded[design], f"UMAP of A549 compound and CRISPR wells, long time point (Fig 2), {design}",
                   palette).show()
'''),
        md('''
## How far does each subset well land from the same well of Original (full)?

For every subset well, the distance in the map between where it is placed and where the same
plate and well lies in Original (full); median per series. For scale: the median distance between
two random wells of Original (full). Main value with the authors' random state (157); range over
random states 0–9 (map refitted each time).
'''),
        code('''
rows = []
for state in [157] + list(tw.SEEDS):
    if state == 157:
        e_full, model = embedded_full, umap_full
    else:
        e_full, model, _ = embed(plates[tw.FULL], random_state=state)
    for design in tw.DESIGNS:
        e = {tw.FULL: e_full}
        for run in (tw.SUBSET, tw.PREDICTED):
            e[run], _, _ = embed(plates[(design, run)], model, columns)
        rows.append(tw.umap_offsets(e).assign(design=design, random_state=state))
offsets = pd.concat(rows, ignore_index=True)
offsets.to_csv(tw.THREE_WAY / "fig2_umap_offsets.csv", index=False)
main = offsets.query("random_state==157").set_index(["design", "run"])
rng = offsets.query("random_state!=157").groupby(["design", "run"])[["median_distance", "median_distance_random_pair_full"]].agg(["min", "max"])
summary = main[["n_wells", "median_distance", "median_distance_random_pair_full"]].round(2).join(rng.round(2))
summary.rename(index=tw.label, level=1)
'''),
        md('''
**What Fig 2 shows, in plain words.** The map is drawn from all 2,799 A549 compound and CRISPR
wells of the full data; the highlighted genes form the clusters the paper points to (e.g. LPAR1
compounds and guides together on the right). Each subset well is then dropped into this map. If
our images gave the same profile as the full data, it would land on top of the same well of the
full data.

They land close: the median distance to their own full-data position is 0.75 map units for
Original (subset) and 1.08 for MicroSplit (subset) in `gene_subset` (random states 0–9:
0.72–0.84 and 1.10–1.17), and 0.73 vs 0.90 in `random_wells` (0.68–0.73 and 0.87–0.94), against
3.7 between two random wells. So both subsets put wells near the right place; MicroSplit wells land
about 1.2–1.4 times farther from it than the raw-image wells. The LPAR1 guides of both subsets join
the LPAR1 cluster on the right.
'''),
    ]


# ---------------------------------------------------------------- key figures


def key_figures_notebook():
    return [
        md('''
# cpg0000 — key figures (three-way)

Fig 4a (both designs) and Fig 5b (`gene_subset`), drawn from the tables the three-way notebooks
saved. Each figure cell starts with the settings to tweak.
'''),
        code('''
import pandas as pd
import plotly.io as pio
import utils
import three_way_cpg0000 as tw
from cellpaintmono.plotting import figure_style as ns
pio.renderers.default = "notebook_connected+plotly_mimetype"
'''),
        md('''
## Fig 4a — retrieve replicates of the same sample

Data: `1.0.calculate-map-cp_3way.ipynb` (tables), `2.generate-map-figure_3way.ipynb` (source table).
Reagents retrieved (q < 0.05), mean over the 12 groups: Original (full) 53 %; Original (subset)
18 % (`gene_subset`) and 25 % (`random_wells`); MicroSplit (subset) 17 % and 16 % (both subsets on
the same 598 published features, D-00-1).
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 120
Y_RANGE = (-0.02, 1.02)
MARKER_SIZE = 1.8
POINTS = "outliers"  # as in the paper; "all" shows every reagent, False none
SERIES = [tw.FULL, tw.SUBSET, tw.PREDICTED]

for design in tw.DESIGNS:
    df = tw.figure_source("Figure_4a_source", design, runs=SERIES)
    fig = tw.box_figure(df, "mean_average_precision", "Modality", ["Compound", "CRISPR", "ORF"], "time", ["short", "long"],
                        "Cell", ["A549", "U2OS"], f"Retrieve replicates of the same sample (Fig 4a), {design}", "mAP",
                        runs=SERIES, width_mm=WIDTH_MM, height_mm=HEIGHT_MM, y_range=Y_RANGE, marker_size=MARKER_SIZE,
                        points=POINTS)
    fig.show()
'''),
        md('''
## Fig 5b — compound vs CRISPR / ORF of its target gene (`gene_subset`)

Data: `4.visualize-similarities_3way.ipynb` (pairs); the null thresholds (dotted) are computed
here once with the authors' code and cached in `three_way/gene_subset/fig5b_thresholds.csv`.
Pairs above the 95th percentile, CRISPR A549 / U2OS: Original (full) 8 / 10 %, Original (subset)
11 / 7 %, MicroSplit (subset) 2 / 14 % (44 pairs per subset panel).
'''),
        code('''
WIDTH_MM, HEIGHT_MM = 180, 120
Y_RANGE = None  # e.g. (-0.7, 0.95)
MARKER_SIZE = 1.6
POINTS = "outliers"  # as in the paper; "all" shows every pair, False none
SERIES = [tw.FULL, tw.SUBSET, tw.PREDICTED]

pairs = tw.figure_source("Figure_5b_source", "gene_subset", runs=SERIES)
thresholds = tw.fig5b_thresholds(utils)
fig = tw.violin_figure(pairs, "cosine_sim", "Genetic_Perturbation", ["CRISPR", "ORF"], "Cell", ["A549", "U2OS"],
                       "Compound–genetic perturbation similarity (Fig 5b), gene_subset", "Cosine similarity",
                       thresholds=thresholds, runs=SERIES, width_mm=WIDTH_MM, height_mm=HEIGHT_MM,
                       marker_size=MARKER_SIZE, y_range=Y_RANGE, points=POINTS)
fig.show()
'''),
    ]


def write(name, cells, keep_outputs=False):
    """Write a notebook; keep_outputs keeps the executed outputs if no code cell changed."""
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "cpm-cpg0000", "language": "python", "name": "cpm-cpg0000"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"c{i:02d}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    path = HERE / name
    if keep_outputs and path.exists():
        old = json.loads(path.read_text())
        old_code = [c["source"] if isinstance(c["source"], list) else c["source"].splitlines(keepends=True)
                    for c in old["cells"] if c["cell_type"] == "code"]
        new_code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
        if [("".join(a)) for a in old_code] != [("".join(b)) for b in new_code]:
            raise SystemExit(f"{name}: code changed, re-run it instead of keeping outputs")
        executed = iter(c for c in old["cells"] if c["cell_type"] == "code")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                prev = next(executed)
                cell["outputs"], cell["execution_count"] = prev["outputs"], prev["execution_count"]
        nb["metadata"] = old["metadata"]
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", path)


NOTEBOOKS = {
    "1.0.calculate-map-cp_3way.ipynb": calc_map_notebook,
    "1.1-1.2.calculate-map-cp-orf_3way.ipynb": orf_notebook,
    "4.visualize-similarities_3way.ipynb": similarities_notebook,
    "2.generate-map-figure_3way.ipynb": figure_notebook,
    "8.create-main-umap_3way.ipynb": umap_notebook,
    "key_figures.ipynb": key_figures_notebook,
}

if __name__ == "__main__":
    import sys

    keep = "--keep-outputs" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(NOTEBOOKS)
    for name in names:
        write(name, NOTEBOOKS[name](), keep_outputs=keep)
