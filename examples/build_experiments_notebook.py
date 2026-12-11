"""Writes examples/feature_fidelity_experiments.ipynb (real data); run it afterwards with
`jupyter nbconvert --to notebook --execute --inplace examples/feature_fidelity_experiments.ipynb`."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Feature fidelity of the real data: original vs MicroSplit, four experiments

CellProfiler features of the original images against the same features of the MicroSplit predictions, for 11 groups of cpg0000, cpg0029, cpg0036 and cpg0039, with the analyses of the example report (`cellpaintmono-hub/example_feature_fidelity_analysis.pdf`).

**What was run.** Every prediction run (`mmse` and the posterior samples `sample_0` to `sample_4`) was compared with the original run, group by group, on the cluster (`examples/cellprofiler_runs/submit_fidelity.sh`). This notebook only reads the saved tables in `/project/cell_paint_mono/fidelity/dataset/<run>/<experiment>/<group>/tables/`: nothing is recomputed and no CellProfiler output is loaded, so it runs in a few minutes.

**Contents**

1. The data: images, cells and headline numbers per group.
2. Per experiment and group: the report figures (segmentation, per-cell agreement, worked example, per-image distortion, well profiles, cell-to-cell spread).
3. mmse against the posterior samples, per group.
4. The four experiments side by side.
5. Interactive views: hover over a point to see which image, well, cell or feature it is.

Set `RUN` below to `"sample_0"` ... `"sample_4"` to see the figures of a posterior sample instead of mmse. The uncertainty analysis of the samples is in `posterior_uncertainty.ipynb`.

**Groups.** One dataset per experiment: cpg0000 gene subset (A549, U2OS), cpg0029 (5 dye sets), cpg0036 (HepG2, U2OS), cpg0039 (AgNP, DILI). The cpg0000 random-wells groups were run too but are left out here (`real_runs.LEFT_OUT`), so cpg0000 is not counted twice.

The excluded images (`cellpaintmono-hub/experiments/excluded_fovs.csv`) are not in any of these results.
""")

code("""
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from PIL import Image as PILImage

from cellpaintmono.fidelity import interactive as ia
import real_runs as rr  # examples/real_runs.py, next to this notebook

RUN = "mmse"  # or "sample_0" ... "sample_4"
DPI = 65  # resolution of the figures shown here; the full-resolution files are in each run's figures/ folder
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

GROUPS = rr.groups()  # leaves out the cpg0000 random-wells groups (rr.LEFT_OUT)
LABELS = ("original", f"MicroSplit {RUN}")


def show(fig):
    fig.set_dpi(DPI)
    display(fig)
    plt.close(fig)


def show_png(path, width=1100):
    # the saved full-resolution PNG, shrunk so the notebook stays small
    img = PILImage.open(path)
    img.thumbnail((width, width))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    display(Image(data=buf.getvalue()))
""")

md("""
## 1. The data

Per group (for `RUN`): plates, images (fields of view) and wells; nuclei found in the original and in the prediction, and the share of original nuclei matched to a predicted nucleus within 8 px. Then three headline numbers explained in the next cell.
""")

code("""
overview = rr.group_overview(GROUPS, RUN)
overview.style.format({c: "{:.2f}" for c in ["matched", "median rho", "W / noise (Cells)",
                                            "fraction of well (Cells)", "well found, offset removed"]})
""")

md("""
**How to read the numbers** (as in the example report):

* **median rho**: per-cell agreement. For every feature, the Spearman correlation between the original and predicted value over matched cells (1 = cells ordered identically); the median over features.
* **W / noise (Cells)**: all features at once, per image. The distance between the original and predicted cell populations (Wasserstein, on 30 principal components) divided by the noise floor, the distance between two random halves of the same cells. 1 = as similar as the original is to itself.
* **fraction of well (Cells)**: the same distance above the noise floor, divided by a typical difference between two wells of the same plate. 0 = no change, 1 = as large as switching wells. It can be negative when the distance is below the noise floor (cpg0039).
* **well found, offset removed**: per-well profiles. The share of predicted well profiles whose most similar original profile is the right well, after removing one offset shared by all wells (per-plate normalisation). With hundreds of wells and many replicate wells per perturbation this is a strict test; chance is 1 / number of wells.
""")

md("""
## 2. Per experiment and group

For each group: the per-feature-group summary (as in the report's table), then the report figures:

* **Segmentation**: nuclei per image, centroid shift of matched nuclei, sizes of unmatched nuclei.
* **Agreement**: example features per matched cell, median rho per family and compartment, granularity by scale.
* **Worked example**: one image, two features, read against the noise floor and the well-to-well yardstick (the run's saved figure).
* **Distortion**: per feature distance / noise floor; per channel as a fraction of a well difference; all features at once.
* **Profiles**: well profile retrieval as measured and with the offset removed; distances between wells kept or not.
* **Spread**: cell-to-cell variation of the prediction relative to the original, per channel.
""")


def group_cells(experiment, group):
    md(f"### {experiment} {group}")
    code(f"""
t = rr.tables(RUN, "{experiment}", "{group}")
summary = rr.by(t["feature_group_summary"], "group")
display(summary[["rho_all", "ratio_to_noise_all", "fraction_of_well_all", "n_features"]].round(2)
        .rename(columns={{"rho_all": "per-cell rho", "ratio_to_noise_all": "distance / noise",
                         "fraction_of_well_all": "fraction of a well difference", "n_features": "features"}}))
figures = rr.report_figures(t, LABELS)
for name in ["segmentation", "agreement"]:
    show(figures[name])
show_png(rr.group_dir(RUN, "{experiment}", "{group}") / "figures" / "worked_example.png")
for name in ["distortion", "profiles", "spread"]:
    show(figures[name])
""")


TITLES = {
    "cpg0000": "JUMP Cell Painting pilot",
    "cpg0029": "Alternate dyes",
    "cpg0036": "EU-OPENSCREEN bioactives",
    "cpg0039": "Live Cell Painting",
}
GROUP_LIST = {
    "cpg0000": ["gene_subset_A549", "gene_subset_U2OS"],
    "cpg0029": ["chromalive", "mitobrilliant", "phalloidin_400ls", "post_chromalive_cp", "standard_cp"],
    "cpg0036": ["HepG2", "U2OS"],
    "cpg0039": ["AgNP", "DILI"],
}
for exp, title in TITLES.items():
    md(f"## {exp}: {title}")
    for g in GROUP_LIST[exp]:
        group_cells(exp, g)

md("""
## 3. mmse against the posterior samples

The same headline numbers for every prediction run. Blue diamond = mmse, orange dots = the five posterior samples. Where the orange dots sit on top of the diamond, sampling changes nothing for that measure; where they sit apart, the samples behave differently from the posterior mean.

* **nuclei matched**, **per-cell rho**, **well found**: higher is better.
* **W / noise floor** and **texture: distance / noise**: lower is better (1 = indistinguishable).
* **SD ratio, StdIntensity**: within-cell intensity variation of the prediction over the original, a texture proxy; 1 = the same, below 1 = too smooth.
""")

code("""
runs_summary = rr.run_summary(GROUPS)
better = {"nuclei matched": "higher", "per-cell rho, median": "higher", "W / noise floor, Cells": "lower",
          "texture: distance / noise": "lower", "SD ratio, StdIntensity (median)": "closer to 1",
          "well found, offset removed": "higher"}
show(rr.plot_runs_by_group(runs_summary, better))
""")

code("""
wide = runs_summary.pivot_table(index=["experiment", "group"], columns=["metric", "run"], values="value")
samples = [f"sample_{i}" for i in range(5)]
table = pd.DataFrame({
    (metric, col): values
    for metric in dict.fromkeys(runs_summary["metric"])
    for col, values in [("mmse", wide[(metric, "mmse")]),
                        ("samples min", wide[metric][samples].min(axis=1)),
                        ("samples max", wide[metric][samples].max(axis=1))]
})
table.round(3)
""")

md("""
## 4. The four experiments side by side

a: all features at once, per image (Cells, Nuclei, Cytoplasm), distance / noise floor; every dot is one image of any of the 11 groups. b: per feature family, the median fraction of a well-to-well difference (negative = below the noise floor). c: the distribution of (a) for Cells.
""")

code("""
show(rr.plot_experiment_comparison(GROUPS, RUN))
""")

md("""
## 5. Interactive views (hover over a point)

Pick a group with `GROUP`. Menus at the top right of a figure switch between mmse and the samples.

* **Nuclei per image**: one dot per image; hover for plate, well, site, counts, matched nuclei and centroid shift.
* **All features at once per image**: one dot per image and compartment; hover for plate, well, site, distance, noise floor and p-value.
* **Per-cell agreement per feature**: one dot per feature (all matched cells); hover for the feature and its rho in every run.
* **Distances between wells**: one dot per pair of wells; hover for the two wells.
* **Matched cells, one feature**: one dot per cell (2,000 random linked cells per group from the posterior analysis); hover for plate, well, site and nucleus number.
""")

code("""
GROUP = ("cpg0036", "U2OS")
rr.image_counts(*GROUP, RUN).show()
""")

code("""
rr.image_distances(*GROUP).show()
""")

code("""
rr.feature_agreement_runs(*GROUP).show()
""")

code("""
rr.well_pair_distances(*GROUP, RUN).show()
""")

code("""
CELLS = Path("/project/cell_paint_mono/fidelity/posterior_comparison") / GROUP[0] / GROUP[1] / "cells.npz"
FEATURE = ("Cells", "Intensity_MeanIntensity_DNA")
saved = dict(np.load(CELLS))
ia.cell_scatter(saved, *FEATURE, " ".join(GROUP)).show()
""")

md("""
## Notes

* **Matching.** Nuclei are matched per image by optimal one-to-one assignment of centroids within 8 px; cells and cytoplasm through their nucleus. Unmatched objects are smaller than average, so per-cell agreement is slightly optimistic for small cells.
* **Yardsticks.** The noise floor shuffles original and predicted cells within an image. The well-to-well yardstick uses 1000 pairs of wells on the same plate, original cells only, and is shared by all runs of a group.
* **Groups differ in size**: cpg0029 groups are one plate each, cpg0036 HepG2 has 16 plates. Profile retrieval over hundreds of wells with replicate wells of the same perturbation is much harder than the 10-well test of the report, and is not comparable across groups; a perturbation-level retrieval test is planned.
* **The original is a separate acquisition**, with its own noise and small registration differences; part of every difference is that, not MicroSplit.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "cellpaintmono (3.10.19)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, Path(__file__).resolve().parent / "feature_fidelity_experiments.ipynb")
print("written")
