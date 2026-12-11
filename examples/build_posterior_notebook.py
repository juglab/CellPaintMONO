"""Writes examples/posterior_uncertainty.ipynb; run it afterwards with
`jupyter nbconvert --to notebook --execute --inplace examples/posterior_uncertainty.ipynb`."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# MicroSplit posterior samples vs mmse: error and uncertainty per CellProfiler feature

**Questions, asked for every CellProfiler feature:**

1. **How much does MicroSplit change it?** (error: prediction vs original)
2. **Do the samples behave differently from mmse?**
3. **Is the uncertainty honest?** When the five samples agree, is the prediction right? When the samples differ, is that the size of the real error?
4. **Does the uncertainty point to the wrong cells?** Are the cells where the samples disagree most the cells with the largest error?

**Setup**

* **Predictions:** per image, MicroSplit gives `mmse` (the posterior mean: the average of many possible unmixed images; the best single guess, but smoothed) and five posterior samples `sample_0` to `sample_4` (individual possible unmixed images; they should differ where the input is ambiguous).
* **Datasets:** 11 groups from 4 experiments, one dataset per experiment (table below):
  * cpg0000: gene subset, in A549 and U2OS. The random-wells groups were run too but are left out (`real_runs.LEFT_OUT`), so cpg0000 is not counted twice.
  * cpg0029: 5 staining protocols (chromalive, mitobrilliant, phalloidin_400ls, post_chromalive_cp, standard_cp)
  * cpg0036: HepG2, U2OS
  * cpg0039: AgNP, DILI
* **Images:** 300 random images per group (all of them if the group has fewer).
* **CellProfiler:** the original, mmse and the 5 samples all went through the same pipeline (the experiment's own). Compartments: nuclei, cells, cytoplasm.
* **Cell matching:** the fidelity runs matched each prediction's nuclei to the original nuclei (`tables/object_pairs.csv`). Cells and cytoplasm follow their nucleus. Only cells found in mmse and in all 5 samples are kept.
* **Units:** every feature is a robust z-score of the original cells (median and MAD), so 1 = one typical cell-to-cell difference in the original.
* **Feature families:**
  * Shape: area, perimeter, eccentricity, ...
  * Zernike shape: the outline described by Zernike moments; higher orders = finer outline detail
  * Neighbours: number of touching neighbours, distances to and angles between nearby cells
  * Intensity: brightness statistics per channel
  * Radial distrib.: how a channel's intensity spreads from the centre to the edge of the object
  * Granularity: the size of bright spots; scale 1 = finest, 16 = coarsest
  * Texture: Haralick texture per channel
  * Colocalisation: correlation and overlap between two channels
  * Skeleton: the mitochondria network, skeletonised (branch ends, trunks, total length); cpg0036 only
  * Sub-object means: averages over the nucleoli inside each nucleus (e.g. mean nucleolus area); cpg0039 only
* **Takeaways** quote these 11 groups.
* **Code:** per-group tables from `examples/posterior_uncertainty.py`; functions in `cellpaintmono.fidelity.posterior` and `posterior_plots`.
""")

code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from cellpaintmono.fidelity import interactive as ia
from cellpaintmono.fidelity import posterior as post
from cellpaintmono.fidelity import posterior_plots as pp
import real_runs as rr  # examples/real_runs.py, next to this notebook

ROOT = Path("/project/cell_paint_mono/fidelity/posterior_comparison")
FIDELITY = Path("/project/cell_paint_mono/fidelity/dataset")
FIGURES = ROOT / "figures"
RUNS = ["mmse"] + [f"sample_{i}" for i in range(5)]
K = 5
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# the groups analysed: cpg0000 gene subset only (the random-wells groups are in rr.LEFT_OUT)
ANALYSED = [tuple(x) for x in rr.groups()[["experiment", "group"]].to_numpy()]
metrics, reliability = pp.load_groups(ROOT, ANALYSED)
metrics["row"] = metrics["experiment"] + " " + metrics["group"]
groups = metrics[["experiment", "group"]].drop_duplicates().to_records(index=False).tolist()
info = pd.DataFrame([pd.read_json(ROOT / e / g / "info.json", typ="series") for e, g in groups])
ALL = f"All {len(groups)} groups"
info[["experiment", "group", "images_with_linked_cells", "images_used", "linked_nuclei"]]
""")

md("""
## How to read the uncertainty measures

* **Idea:** if the uncertainty is honest, the original value of a cell behaves like **one more sample**: nothing sets it apart from the five samples.
* **Checks and their targets:**

| Check | Honest uncertainty | Overconfident (samples too similar) |
|---|---|---|
| Original inside the range (min to max) of the 5 samples | in 4 of 6 cells = **67%** | far fewer |
| Rank of the original among the 5 sorted samples | each of the 6 positions in 1/6 of cells (flat histogram) | piles up below all or above all (U shape) |
| Agreement (Spearman rho) between two samples vs between a sample and the original | equal | samples agree with each other more than with the original |
| Error of the sample average vs spread of the samples | equal (on the diagonal) | error larger |

* **Spread vs error** (`spread_error_rho`): Spearman rho across cells between a cell's spread and its error (0 = no relation). This check does not need the spread to be the right size.
* **Tested on simulated data** (`tests/test_posterior.py`): honest samples give 67% inside the range and a flat histogram; samples 5 times too narrow give under 30% and a U shape.
* **Caveat:** the original is a separate acquisition, with its own camera noise and small registration differences. MicroSplit cannot know about this noise, so the uncertainty will always look somewhat overconfident. What matters is by how much, and where.
""")

md("""
## 1. A worked example: one group, a few features, 30 cells

* **Data:** cpg0036 U2OS (channels DNA, ER, AGP, Mito), 30 random linked cells.
* **Predictions:** original, mmse, 5 samples.
* **Features:** 4 examples: nuclear area (`AreaShape_Area`), cell mean intensity of DNA and of Mito, cell granularity of Mito at scale 3.
* **Analysis:** none; the robust-z value of each cell.
* **Plot:** dot plot, one panel per feature, one column per cell. Grey dot = original, blue diamond = mmse, orange dots = the 5 samples (orange bar = their range), black cross = original outside that range.
* **Takeaway:** a short orange bar means MicroSplit is sure; a black cross next to a short bar means it is sure *and wrong*. In this group the original is inside the range in only about 1 in 4 cells (median over families 26%; honest = 67%).
""")

code("""
EXAMPLE = ("cpg0036", "U2OS")
cells = dict(np.load(ROOT / EXAMPLE[0] / EXAMPLE[1] / "cells.npz"))
examples = [
    ("Nuclei", "AreaShape_Area"),
    ("Cells", "Intensity_MeanIntensity_DNA"),
    ("Cells", "Intensity_MeanIntensity_Mito"),
    ("Cells", "Granularity_3_Mito"),
]
examples = [(c, f) for c, f in examples if f in set(cells[f"{c}/features"])]
fig = pp.plot_cell_examples(cells, examples)
pp.save(fig, FIGURES / "01_cell_examples")
fig = pp.plot_cell_examples(cells, examples)
""")

md("""
## 2. mmse vs samples vs the average of the samples

**Question:** does a single posterior sample reproduce the original as well as mmse does? And does averaging the 5 samples help?

**Three predictions are compared to the original:**

| Name | Predicted value of a cell |
|---|---|
| mmse | the cell's value in the mmse image |
| one sample | the cell's value in one sample image (done for each of the 5 samples, then averaged) |
| average of the samples (purple) | the cell's 5 sample values averaged first, then compared |

**Measure 1: per-cell agreement (Spearman rho, higher is better).** Spearman rho is the same thing as the Spearman correlation. It is **not** taken between two cells; it is taken **per feature, across many cells**:

1. Pick one feature (say, mean DNA intensity of the nucleus) and one group of images.
2. Every linked cell (the same cell found in the original and in the prediction) gives two numbers: its original value and its predicted value.
3. Rank all cells by their original value (1st, 2nd, 3rd, ...), and separately by their predicted value.
4. Rho is the correlation of these two rankings. It asks: **does the prediction put the cells in the same order as the original?** 1 = same order, 0 = no relation.

Rho only looks at the order, not the values: a prediction that is twice as bright everywhere still gets rho = 1. The next two measures cover that.

**Measure 2: error (RMS, lower is better).** Per cell, predicted minus original; square, average over cells, take the square root. In robust z, so 1 = one typical cell-to-cell difference in the original.

**Measure 3: variation kept (SD ratio).** How much the cells differ from each other in the prediction, divided by how much they differ in the original. 1 = same; below 1 = the prediction makes cells look more alike than they are.

**From one number per feature to one number per bar:** each measure gives one number per feature and group. A bar is the median of these over all features in a family (and over the groups being shown).

**Order:** each experiment on its own first (2a), then all groups pooled (2b).
""")

md("""
### 2a. Per experiment

* **Data:** one experiment at a time, its groups pooled (cpg0000: 2 groups, cpg0029: 5, cpg0036: 2, cpg0039: 2).
* **Table:** median over all features and the experiment's groups; last row = all 11 groups.
* **Plots:** the same 3-panel bars as in 2b, one figure per experiment.
* **Takeaways:**
  * The pattern is the same in every experiment: mmse and one sample are almost equal (rho differs by at most 0.005), and the average of the samples is a little better (rho +0.002 to +0.020, error 3 to 8% lower).
  * How well the original is reproduced differs much more between experiments than between mmse and samples. Median rho of mmse: cpg0039 0.93, cpg0000 0.83, cpg0029 0.77, cpg0036 0.74. Error: 0.59, 0.78, 1.00, 1.04.
  * cpg0039 is good for almost every family (Intensity, Texture, Shape, Radial distrib. rho 0.93 to 0.95).
  * cpg0029 has the worst Granularity: rho 0.45, error 2.56 (vs 0.87 to 1.43 elsewhere).
  * cpg0036 is the only experiment where predictions come out clearly too uniform: SD ratio 0.93 overall, Intensity 0.90, Skeleton 0.81. It also has the worst Zernike shape (rho 0.29) and Radial distrib. (0.52).
  * Colocalisation is too uniform (SD ratio 0.87) in cpg0000, cpg0029 and cpg0036, but not in cpg0039 (1.05).
""")

code("""
cols = ["rho_mmse", "rho_sample", "rho_sample_mean", "rmse_mmse", "rmse_sample", "rmse_sample_mean",
        "sd_ratio_mmse", "sd_ratio_sample"]
by_exp = metrics.groupby("experiment")[cols].median()
by_exp.insert(0, "groups", metrics.groupby("experiment")["group"].nunique())
by_exp.loc[ALL] = [len(groups)] + metrics[cols].median().tolist()
by_exp["groups"] = by_exp["groups"].astype(int)
by_exp.round(3)
""")

code("""
for exp in sorted(metrics["experiment"].unique()):
    m_exp = metrics[metrics["experiment"] == exp]
    names = ", ".join(sorted(m_exp["group"].unique()))
    display(Markdown(f"#### {exp} ({names})"))
    fig = pp.plot_mmse_vs_samples(m_exp, exp)
    pp.save(fig, FIGURES / "per_experiment" / f"{exp}_mmse_vs_samples")
    pp.plot_mmse_vs_samples(m_exp, exp)
    plt.show()
""")

code("""
# rho of mmse per family and experiment (the other measures: change the column)
t = metrics.groupby(["family", "experiment"])["rho_mmse"].median().unstack()
t = t.loc[[f for f in pp.present_families(metrics) if f in t.index]]
t.index = [pp.family_label(f) for f in t.index]
t.round(2)
""")

md("""
### 2b. All experiments together

* **Data:** all 11 groups, all linked cells.
* **Plot:** horizontal grouped bars, 3 panels (rho, error, SD ratio), one row per family. The table below gives the numbers.
* **Takeaway:** mmse and one sample are almost the same (median rho 0.796 vs 0.792). The average of 5 samples is slightly better than mmse (rho 0.808; error 0.86 vs 0.92). Variation is kept for most families (SD ratio about 1); Colocalisation (0.87) and Skeleton (0.81 to 0.86) come out too uniform. Pooling hides the large differences between experiments shown in 2a.
""")

code("""
fig = pp.plot_mmse_vs_samples(metrics, ALL)
pp.save(fig, FIGURES / "02_mmse_vs_samples")
fig = pp.plot_mmse_vs_samples(metrics, ALL)
""")

code("""
by_family = metrics.groupby("family")[cols].median().loc[pp.present_families(metrics)]
by_family.index = [pp.family_label(f) for f in by_family.index]
by_family.round(3)
""")

md("""
### Per image: is the cell population of the samples closer to the original?

* **Data:** all groups; the existing fidelity tables (`distortion_per_feature.csv`) of the mmse run and of each sample run.
* **Features:** all (features with no spread in the original left out).
* **Measure:** per image and feature, the distance between the predicted and the original cell populations, divided by the noise floor (the distance between two random halves of the original population). 1 = as close as noise. Same measure as Figure 5a of the example report.
* **Grouping:** per feature and group; samples summarised by their median (line = range of the 5).
* **Plot:** left: log-log scatter, x = mmse, y = samples, one dot per feature and group; below the dashed diagonal the samples are closer. Right: grouped bars, median per family.
* **Takeaway:** the samples are closer than mmse for 69% of features, but only slightly (median 1.84 vs 1.89 times the noise floor). Shape, Neighbours and Zernike shape are within noise (below 1); Colocalisation is furthest off (3.4).
""")

code("""
dist = pd.concat(
    [pp.load_distortion(FIDELITY, e, g, RUNS).assign(experiment=e, group=g) for e, g in groups],
    ignore_index=True,
)
fig = pp.plot_distortion_mmse_vs_samples(dist, ALL)
pp.save(fig, FIGURES / "03_distortion_mmse_vs_samples")
fig = pp.plot_distortion_mmse_vs_samples(dist, ALL)
""")

md("""
## 3. Is the uncertainty honest?

### Agreement between samples vs agreement with the original

* **Data:** all groups, all linked cells. **Features:** all.
* **Measure:** per feature, Spearman rho over cells: x = sample vs sample (mean over pairs of samples), y = sample vs original.
* **Plot:** scatter, one dot per feature and group, coloured by family, one panel per compartment. Dashed diagonal = honest; below it the samples agree with each other but not with the original.
* **Takeaway:** virtually every dot (99.99%) is below the diagonal: the samples agree with each other (median rho 0.95) much more than with the original (0.79). The samples are too similar: overconfident.
""")

code("""
fig = pp.plot_agreement_between_samples(metrics, ALL)
pp.save(fig, FIGURES / "04_agreement_between_samples")
fig = pp.plot_agreement_between_samples(metrics, ALL)
""")

md("""
### Error against uncertainty, per feature

* **Data:** all groups, all linked cells. **Features:** all.
* **Measures:** x = spread of the 5 samples (root mean of the per-cell variance); y = RMS error of the per-cell sample average, scaled by sqrt(5/6) so that honest uncertainty lies on the diagonal.
* **Plot:** log-log scatter, one dot per feature and group, coloured by family, one panel per compartment.
* **Takeaway:** practically every feature lies above the diagonal (error larger than spread). The median spread is 39% of the size needed to match the error.
""")

code("""
fig = pp.plot_error_vs_uncertainty(metrics, ALL)
pp.save(fig, FIGURES / "05_error_vs_uncertainty")
fig = pp.plot_error_vs_uncertainty(metrics, ALL)
""")

md("""
### Where does the original fall among the five samples?

* **Data:** all groups, all linked cells. **Features:** all.
* **Measure:** per cell, the rank of the original among the 5 sorted samples (0 = below all, 5 = above all; ties split evenly); per feature, the fraction of cells at each of the 6 positions.
* **Grouping:** median over features and groups, per family.
* **Plot:** bar histogram, one small panel per family; dashed line = honest (1/6 each).
* **Takeaway:** a clear U shape: the original is below all samples in 35% of cells and above all in 38% (mean over features); each middle position holds only 6 to 8% (honest = 17%).
""")

code("""
fig = pp.plot_rank_histograms(metrics, ALL)
pp.save(fig, FIGURES / "06_rank_histograms")
fig = pp.plot_rank_histograms(metrics, ALL)
""")

md("""
### How much of the miss is a shift shared by a whole image?

* **Data:** all groups, all linked cells. **Features:** all.
* **Analysis:** per image and feature, the median over the image's cells of (sample average minus original) (a shift shared by the whole image: e.g. all cells a bit brighter) is subtracted, and the inside-range check is repeated. Normalising each plate to its controls removes such shifts anyway. Also shown: the shift's share of the squared error of the sample average.
* **Plot:** left: horizontal bars per family, inside-range rate as measured (orange) and with the shift removed (purple); right: grey bars, the shift's share of the error.
* **Takeaway:** removing the shift helps only a little (inside range 25% to 30%). The shift is 19 to 31% of the error for Intensity, Texture, Colocalisation, Skeleton and Sub-object means, but 5% or less for the shape families, Neighbours, Granularity and Radial distrib. Most of the miss is cell by cell.
""")

code("""
fig = pp.plot_offset_effect(metrics, ALL)
pp.save(fig, FIGURES / "06b_offset_effect")
fig = pp.plot_offset_effect(metrics, ALL)
""")

md("""
## 4. Does the uncertainty point to the wrong cells?

* **Data:** all groups, all linked cells. **Features:** all.
* **Analysis:** per feature, cells split into 10 equal-size bins by their spread (most to least certain); per bin the median spread and the RMS error. Then the median over the features of a family.
* **Plot:** line plot, one line per family, x = spread, y = error; dashed diagonal = spread the right size. Left: error of the sample average; right: error of mmse. The table below gives the per-family medians.
* **Takeaway:** every line rises: the 10% most uncertain cells have 1.3 to 2.7 times the error of the 10% most certain. So the spread does flag the worse cells, but it stays too small: in the most uncertain bin the spread is 38% (Colocalisation) to 113% (Zernike shape) of the error. Spearman rho between spread and error across cells: median 0.30.
""")

code("""
fig = pp.plot_reliability(reliability, metrics, ALL)
pp.save(fig, FIGURES / "07_reliability")
fig = pp.plot_reliability(reliability, metrics, ALL)
""")

code("""
t = metrics.groupby("family")[["spread_error_rho", "coverage", "coverage_offset_removed", "spread_skill",
                               "spread_skill_offset_removed"]].median()
t = t.loc[pp.present_families(metrics)]
t.index = [pp.family_label(f) for f in t.index]
t.columns = ["spread vs error, rho across cells", "inside sample range", "inside, shift removed",
             "spread / error", "spread / error, shift removed"]
t.round(2)
""")

md("""
## 5. Per channel and per feature

### Channels

* **Data:** all groups. Channels: cpg0000 DNA, ER, RNA, AGP, Mito; cpg0029 also Actin, GP and live dyes CL488R, CL488Y, CL561YE; cpg0036 DNA, ER, AGP, Mito; cpg0039 CorrGFP, CorrPI.
* **Features:** single-channel families only (Intensity, Radial distrib., Granularity, Texture).
* **Grouping:** median over features, compartments and groups, per family and channel.
* **Plot:** 3 heatmaps, families (rows) by channels (columns): error of mmse (RMS), spread of the samples, inside-range rate (blue = above 67%, red = below).
* **Takeaway:** Actin and GP (cpg0029) have the largest error (about 1.75), then AGP (1.31) and Mito (1.17); CorrGFP, CorrPI, RNA and ER the smallest (0.54 to 0.81). The inside-range rate is far below 67% for every channel (median over families 20 to 34%); lowest for Actin, GP, AGP, CorrGFP/PI and Mito.
""")

code("""
fig = pp.plot_channel_heatmaps(metrics, ALL)
pp.save(fig, FIGURES / "08_channels")
fig = pp.plot_channel_heatmaps(metrics, ALL)
""")

md("""
### Granularity by scale (fine to coarse texture)

* **Data:** all groups pooled; whole cells only.
* **Features:** `Granularity_1` to `Granularity_16` per channel (scale 1 = finest).
* **Measures:** per-cell Spearman rho with the original (solid = mmse, dotted = one sample), spread of the samples, inside-range rate.
* **Grouping:** median per channel and scale.
* **Plot:** 3 line plots, x = scale, one line per channel; dashed line = 67%.
* **Takeaway:** scale 1 is reproduced well (rho 0.90), then drops at scale 2 (0.53) and falls to 0.32 to 0.37 at scales 13 to 16, matching the example report. The spread grows with scale, so the inside-range rate rises from 23% to about 58%: coarse scales are uncertain, and the samples partly show it.
""")

code("""
fig = pp.plot_granularity_scales(metrics, ALL)
pp.save(fig, FIGURES / "09_granularity_scales")
fig = pp.plot_granularity_scales(metrics, ALL)
""")

md("""
### The worst-reproduced features, and what the samples say about them

* **Data:** all groups; features present in at least 3 groups; sub-object means left out.
* **Ranking:** by per-cell Spearman rho of mmse vs the original (median over groups); the worst 25 are shown.
* **Plot:** horizontal grouped bars per feature: blue = mmse vs original, orange = sample vs original, green = sample vs sample. A long green bar next to short blue and orange bars = the samples agree with each other but not with the original.
* **Takeaway:** the worst are coarse DNA granularity (scales 13 to 16; rho 0.10 at scale 16), high-order Zernike moments of cells and cytoplasm (orders 8 and 9), and the radial CV of AGP (rho 0.10 to 0.24). For all of them the samples agree with each other better (rho 0.47 to 0.76) than with the original.
* **Output:** `feature_atlas.csv` (output folder): one row per compartment and feature with all these measures (medians over groups), for looking up any feature.
""")

code("""
keys = ["compartment", "feature", "family", "channel", "channels", "scale"]
atlas = (
    metrics.groupby(keys, dropna=False)
    .agg(
        n_groups=("group", "size"),
        rho_mmse=("rho_mmse", "median"),
        rho_sample=("rho_sample", "median"),
        rho_between_samples=("rho_between_samples", "median"),
        rmse_mmse=("rmse_mmse", "median"),
        rmse_sample=("rmse_sample", "median"),
        spread=("spread", "median"),
        spread_skill=("spread_skill", "median"),
        coverage=("coverage", "median"),
        spread_error_rho=("spread_error_rho", "median"),
        sd_ratio_mmse=("sd_ratio_mmse", "median"),
        sd_ratio_sample=("sd_ratio_sample", "median"),
    )
    .reset_index()
)
atlas.to_csv(ROOT / "feature_atlas.csv", index=False)
fig = pp.plot_top_features(atlas[atlas["n_groups"] >= 3], 25, "Worst 25 features (in at least 3 groups)")
pp.save(fig, FIGURES / "10_worst_features")
fig = pp.plot_top_features(atlas[atlas["n_groups"] >= 3], 25, "Worst 25 features (in at least 3 groups)")
""")

md("""
## 6. Per experiment

* **Data:** one experiment at a time, all of its groups pooled.
* **Features:** all that the experiment's pipeline measures; channel names are the experiment's own.
* **Plots** per experiment: rank histograms (part 3) and channel heatmaps (part 5). The mmse vs samples bars per experiment are in part 2a.
* **Takeaway:** all four experiments are overconfident: the original is inside the sample range in 19% (cpg0000), 20% (cpg0036, cpg0039) and 31% (cpg0029) of cells. Agreement with the original is highest in cpg0039 (median rho 0.93) and lowest in cpg0036 (0.74).
""")

code("""
for exp in sorted(metrics["experiment"].unique()):
    m_exp = metrics[metrics["experiment"] == exp]
    names = ", ".join(sorted(m_exp["group"].unique()))
    display(Markdown(f"### {exp} ({names})"))
    for make, stem in [(pp.plot_rank_histograms, "rank_histograms"), (pp.plot_channel_heatmaps, "channels")]:
        fig = make(m_exp, exp)
        pp.save(fig, FIGURES / "per_experiment" / f"{exp}_{stem}")
        make(m_exp, exp)
    plt.show()
""")

md("""
## 7. All groups side by side

* **Data:** every group as its own row.
* **Features:** all, grouped by family (columns).
* **Grouping:** median over features and compartments, per group and family.
* **Plots:** 6 heatmaps, groups (rows) by families (columns):
  1. original inside the sample range (67% = honest)
  2. the same after removing each image's shared shift
  3. Spearman rho across cells between spread and error (0 = no relation)
  4. per-cell Spearman rho of mmse with the original
  5. gap: rho(sample vs sample) minus rho(sample vs original) (0 = honest)
  6. rho(mmse) minus rho(one sample)
* **Blank squares:** that pipeline does not measure the family: no Neighbours in cpg0039; Skeleton only in cpg0036; Sub-object means only in cpg0039.
* **Takeaway:** no group is honest: group medians of the inside-range rate are 24 to 43% (cpg0029 protocols highest; cpg0039 DILI and cpg0036 U2OS lowest), and the gap is above 0 in every square (0.02 to 0.39). mmse beats one sample by at most 0.02 rho. Agreement with the original differs most between groups: median rho 0.58 (cpg0036 HepG2) to 0.92 (cpg0039 AgNP).
""")

code("""
overview = [
    ("coverage", f"Original inside the range of the {K} samples (honest = 67%)",
     dict(center=4 / 6, vmin=0, vmax=1, fmt="{:.0%}", cmap="RdBu")),
    ("coverage_offset_removed", f"Same, after removing each image's shared shift (honest = 67%)",
     dict(center=4 / 6, vmin=0, vmax=1, fmt="{:.0%}", cmap="RdBu")),
    ("spread_error_rho", "Do uncertain cells have larger errors? rho across cells (0 = no)",
     dict(fmt="{:.2f}", cmap="viridis", vmin=0)),
    ("rho_mmse", "Per-cell agreement of mmse with the original (rho)",
     dict(fmt="{:.2f}", cmap="viridis", vmax=1)),
]
for col, label, kw in overview:
    fig = pp.plot_group_overview(metrics, col, label, **kw)
    pp.save(fig, FIGURES / f"11_overview_{col}")
    pp.plot_group_overview(metrics, col, label, **kw)
plt.show()
""")

code("""
metrics["gap"] = metrics["rho_between_samples"] - metrics["rho_sample"]
metrics["mmse_minus_sample"] = metrics["rho_mmse"] - metrics["rho_sample"]
for col, label in [
    ("gap", "Samples agree with each other more than with the original by (rho)"),
    ("mmse_minus_sample", "mmse agrees with the original better than one sample by (rho)"),
]:
    fig = pp.plot_group_overview(metrics, col, label, center=0, fmt="{:.2f}", cmap="RdBu_r")
    pp.save(fig, FIGURES / f"11_overview_{col}")
    pp.plot_group_overview(metrics, col, label, center=0, fmt="{:.2f}", cmap="RdBu_r")
plt.show()
""")

md("""
## 8. Ranking of all CellProfiler features

* **Data:** all groups.
* **Features:** all, with the channel in a name replaced by `{ch}` (`Intensity_MeanIntensity_{ch}`), so channels with different names pool across experiments.
* **Grouping:** median over the groups of an experiment, then the median over experiments (each experiment counts once).
* **Scores** (percentiles from 0 to 100 among all measurements compared):
  * **Difference index** (0 = best, 100 = worst): mean of the percentile ranks of the error (RMS, mmse and one sample averaged) and of the per-cell disagreement (1 - Spearman rho, mmse and one sample averaged).
  * **Uncertainty index** (0 = the samples agree, 100 = they disagree most): percentile rank of the spread of the samples.
  * Also: `uncertainty_vs_error` (spread / error, 1 = the uncertainty is as large as the error) and the inside-range rate.
* **Kept:** the main ranking uses the 538 measurements found in all 4 experiments (2137 in at least one).
* **Outputs:** `feature_ranking_common_measurements.csv` (main ranking), `feature_ranking_all_measurements.csv` (all, column `experiments`), `feature_ranking_exact_features.csv` (exact feature names, channel included).
* **Table** below: the main ranking, best first.
""")

code("""
n_exp = metrics["experiment"].nunique()
rank = post.feature_ranking(metrics, "measurement", min_experiments=n_exp)
rank_all = post.feature_ranking(metrics, "measurement")
rank_exact = post.feature_ranking(metrics, "feature")
rank.to_csv(ROOT / "feature_ranking_common_measurements.csv", index=False)
rank_all.to_csv(ROOT / "feature_ranking_all_measurements.csv", index=False)
rank_exact.to_csv(ROOT / "feature_ranking_exact_features.csv", index=False)
display(Markdown(f"{len(rank)} measurements found in all {n_exp} experiments ({len(rank_all)} in at least one)."))
show = ["measurement", "compartment", "family", "difference_index", "uncertainty_index", "error_mmse",
        "error_sample", "rho_mmse", "rho_sample", "uncertainty", "uncertainty_vs_error", "inside_sample_range"]
rank[show].round(3)
""")

md("""
### Best and worst reproduced measurements (found in every experiment)

* **Data:** the 538 measurements found in all experiments.
* **Plot:** 2 panels of horizontal grouped bars, the 25 best and the 25 worst by difference index: error of mmse, error of one sample, spread of the samples. Label colours = feature family.
* **Takeaway:** the best are mostly Shape (15 of 25: e.g. nuclear area, radius, diameter), plus intensity (6) and the finest granularity (3). The worst are mostly high-order Zernike moments (20 of 25) and coarse granularity (4).
""")

code("""
fig = pp.plot_ranking_extremes(rank, 25, f"Measurements found in all {n_exp} experiments")
pp.save(fig, FIGURES / "12_ranking_best_worst")
fig = pp.plot_ranking_extremes(rank, 25, f"Measurements found in all {n_exp} experiments")
""")

md("""
### Is a measurement good or bad everywhere, or only in some experiments?

* **Data:** the 15 best and 15 worst measurements of the ranking.
* **Value:** error (mean of the mmse and one-sample RMS errors), median over each experiment's groups and channels.
* **Plot:** heatmap, measurements (rows) by experiments (columns); the black line separates the best (top) from the worst (bottom).
* **Takeaway:** consistent across experiments: the best 15 have an error of 0.23 to 0.70 in every experiment, the worst 15 have 0.85 to 3.18. Whether a measurement is reproduced well depends on the measurement, not the dataset.
""")

code("""
fig = pp.plot_ranking_by_experiment(metrics, rank, 15, "error")
pp.save(fig, FIGURES / "13_ranking_by_experiment_error")
fig = pp.plot_ranking_by_experiment(metrics, rank, 15, "error")
""")

md("""
### Where is the uncertainty strongest?

* **Data:** the 538 measurements found in all experiments.
* **Plots:**
  * horizontal bars, the 25 most uncertain measurements: spread of the samples and error of one sample (left); inside-range rate (right, grey)
  * heatmap like the one above for the spread: 15 least and 15 most uncertain measurements by experiment
* **Takeaway:** all 25 most uncertain measurements are Zernike moments. They are also among the worst reproduced, but here the spread comes closest to the error (spread / error about 0.7; inside the range in about half the cells).
""")

code("""
fig = pp.plot_most_uncertain(rank, 25, f"Most uncertain measurements (all {n_exp} experiments)")
pp.save(fig, FIGURES / "14_most_uncertain")
fig = pp.plot_most_uncertain(rank, 25, f"Most uncertain measurements (all {n_exp} experiments)")
""")

code("""
fig = pp.plot_ranking_by_experiment(metrics, rank, 15, "uncertainty")
pp.save(fig, FIGURES / "15_ranking_by_experiment_uncertainty")
fig = pp.plot_ranking_by_experiment(metrics, rank, 15, "uncertainty")
""")

md("""
### Every measurement on one map

* **Data:** the 538 measurements found in all experiments.
* **Plot:** scatter, x = error (how much MicroSplit changes it), y = spread of the samples (how uncertain they are), one dot per measurement, coloured by family; dashed diagonal = spread equals error.
* **Reading:** bottom left = reproduced well, samples agree. Far right, near the diagonal = changed, but the samples show it. Far right and low = changed without the samples showing it.
* **Takeaway:** no measurement reaches the diagonal (spread / error 0.09 to 0.77, median 0.35). Zernike shape and Granularity have large errors but come closest to it; Colocalisation and Intensity have errors with little spread (spread / error 0.16 and 0.26): the silent misses. The table below gives the medians per family.
""")

code("""
fig = pp.plot_feature_map(rank, 6, f"Measurements found in all {n_exp} experiments")
pp.save(fig, FIGURES / "16_feature_map")
fig = pp.plot_feature_map(rank, 6, f"Measurements found in all {n_exp} experiments")
""")

code("""
fam_rank = rank.groupby("family")[["difference_index", "uncertainty_index", "error_mmse", "error_sample",
                                     "uncertainty", "uncertainty_vs_error", "inside_sample_range"]].median()
fam_rank = fam_rank.sort_values("difference_index")
fam_rank.index = [pp.family_label(f) for f in fam_rank.index]
fam_rank.round(2)
""")

md("""
## 9. Interactive views (hover over a point)

Change `GROUP` and `FEATURES` to look at any group and feature. Saved cells: 2,000 random linked cells per group (`cells.npz`).

* **Cells:** one dot per matched cell, original (x) against prediction (y), robust z. Hover for the plate, well, site, nucleus number and the range of the five samples; the menu (top right) switches between mmse and each sample.
* **Features:** one dot per feature (colour = family, shape = compartment). Hover for the feature name and its rho values; the menu switches between mmse vs original, sample vs original and sample vs sample.
* **Ranking map:** the map of section 8 with hover.
""")

code("""
GROUP = ("cpg0036", "U2OS")
FEATURES = [("Nuclei", "AreaShape_Area"), ("Cells", "Intensity_MeanIntensity_Mito"), ("Cells", "Granularity_3_Mito")]
group_cells = dict(np.load(ROOT / GROUP[0] / GROUP[1] / "cells.npz"))
for comp, feat in FEATURES:
    if feat in set(group_cells[f"{comp}/features"]):
        ia.cell_scatter(group_cells, comp, feat, " ".join(GROUP)).show()
    else:
        print(f"{comp} {feat} is not measured in {GROUP}")
""")

code("""
m_group = metrics[(metrics["experiment"] == GROUP[0]) & (metrics["group"] == GROUP[1])]
ia.feature_agreement(m_group, f"{' '.join(GROUP)}: per-cell agreement per feature").show()
""")

code("""
ia.feature_map(rank, f"Measurements found in all {n_exp} experiments (hover for the name)").show()
""")

md("""
## 10. Summary in numbers

* Medians over all features and groups, computed from the groups loaded at the top.
""")

code("""
med = metrics.median(numeric_only=True)
fam = metrics.groupby("family").median(numeric_only=True)
worst_cov = fam["coverage"].idxmin()
best_cov = fam["coverage"].idxmax()
dmed = dist.groupby(["experiment", "group", "compartment", "feature", "run"])["ratio_to_noise"].first().unstack("run")
closer = (dmed[[f"sample_{i}" for i in range(5)]].median(axis=1) < dmed["mmse"]).mean()
lines = [
    f"* **Per-cell agreement with the original** (median over all features and groups): mmse rho = {med.rho_mmse:.3f}, "
    f"one sample {med.rho_sample:.3f}, average of 5 samples {med.rho_sample_mean:.3f}.",
    f"* **Error** (robust z): mmse {med.rmse_mmse:.3f}, one sample {med.rmse_sample:.3f}, average of 5 samples {med.rmse_sample_mean:.3f}.",
    f"* **Per image**, the sample populations are closer to the original than mmse for {closer:.0%} of features.",
    f"* **Uncertainty size**: the original lies inside the range of the 5 samples in {med.coverage:.0%} of cells "
    f"(honest: 67%); the samples agree with each other at rho {med.rho_between_samples:.3f} but with the original at {med.rho_sample:.3f}. "
    f"Error / uncertainty ratio: the spread is {med.spread_skill:.0%} of the size needed.",
    f"* After removing each image's shared shift: inside the range in {med.coverage_offset_removed:.0%} of cells; "
    f"the shift is {med.offset_share:.0%} of the squared error of the sample average (median over features).",
    f"* Families: lowest inside-range rate {pp.family_label(worst_cov)} ({fam.loc[worst_cov, 'coverage']:.0%}), "
    f"highest {pp.family_label(best_cov)} ({fam.loc[best_cov, 'coverage']:.0%}).",
    f"* **Uncertainty points to wrong cells**: correlation across cells between spread and error, median rho = {med.spread_error_rho:.2f} "
    f"(range over families {fam['spread_error_rho'].min():.2f} to {fam['spread_error_rho'].max():.2f}).",
]
display(Markdown("\\n".join(lines)))
""")

md("""
## Methods and caveats

* **Cells.** Original nuclei matched (within 8 px) in mmse and in all five samples, through the fidelity runs' `object_pairs.csv`; cells and cytoplasm through their parent nucleus. Cells missed in any prediction are left out; they are smaller than average (see the example report), so per-cell numbers may be slightly optimistic.
* **Images.** 300 random images per group (seed 0), or all if fewer. The excluded images of `cellpaintmono-hub/experiments/excluded_fovs.csv` are not in the fidelity inputs.
* **Features.** All numeric measurements except bookkeeping (as in the fidelity runs), at most 5% missing, non-zero spread in the original; first central moments (zero by definition) dropped. Robust z with the original median and MAD of the loaded images, clipped at ±10.
* **Measures.** `rho_*`: Spearman per feature over linked cells. `spread`: root mean of the per-cell variance of the 5 samples. `spread_skill` = spread × sqrt(6/5) / RMS error of the sample average (1 = honest; the factor corrects for the average of only 5 samples). `coverage` and rank histogram as above, ties split evenly. Reliability bins: 10 equal-count bins of the per-cell spread; binning on the same noisy 5-sample spread flattens the curves a little.
* **The original is not noise-free.** It is a separate acquisition; its noise and registration differences are part of every error but not something the posterior can know about. Overconfidence is therefore overstated to some extent. A second acquisition of the same field would measure that floor directly.
* **Five samples** give a rough spread per cell; feature-level conclusions pool thousands of cells and are stable, single cells are not.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "cellpaintmono (3.10.19)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, Path(__file__).resolve().parent / "posterior_uncertainty.ipynb")
print("written")
