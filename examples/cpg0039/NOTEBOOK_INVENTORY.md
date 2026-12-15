# cpg0039 (Garcia-Fossa 2025, live-cell painting): inventory of the authors' notebooks

Every analysis and profiling notebook in the two authors' repositories, what it makes, what it
reads and whether our test subsets can support it. Pristine copies: `original_notebooks/`
(see `original_notebooks/SOURCE.md`). Figure numbers are those of the published MBoC paper.

Our subsets (split group `Huh7`): **AgNP** = Ag100 (all 8 doses) + Non-treated wells of the 3 AgNP
plates, 90 wells, 4 of 16 fields per well; **DILI** = every well of the 3 imaged 2022 plates
(177 wells, 141 of them in the paper's Fig 4 table), 4 of 25 fields per well. No Ag40, DMSO,
Acidification or 2023 DILI wells.

Categories: **(a)** runs on our subsets; **(b)** runs, but the subset is too small to mean much;
**(c)** needs data the subsets do not have (kept and run on Original (full) only, as a check).

## Figure notebooks (`livecellpainting/notebooks/`, fefossa/livecellpainting @ f0575bf)

| Notebook | Paper figure | Reads (published file) | Category | Notes |
|---|---|---|---|---|
| `Figure2_AOAcidification/Acidic_Vesicles_Distribution.ipynb` | Fig 2A, 2B (box plots + independent t-tests), 2C (concentric-ring lines) | `2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized_negcon.csv`, then pyComBat by plate inside the notebook | **(c)** | Acidification plates are MicroSplit training data, not test data. The 2C cell uses a variable `annotated` that no cell defines (the cell that built it is missing), so 2C cannot run as deposited. |
| `Figure3_AgNP/tSNE.ipynb` | Fig 3A (t-SNE, 100 iterations, mean ± SD) and Supp. Fig S6 (Ag40) | `2021_10_08_AgNPViability/2_FeatSelect_negconNonTrAndAgNP_pycombat.csv` | **(a)** for the Ag100 + Non-treated parts; **(c)** for Ag40 | `tsne_generator` uses `random_state=42` in every iteration, so the 100 runs are identical (SD = 0). |
| `Figure3_AgNP/Random_Forest.ipynb` | Fig 3B (random-forest half of the selection) | same pyComBat AgNP file | **(a)** Ag100; **(c)** Ag40 | Non-treated vs Ag100 0.556 + 1.111 µM, 100 iterations, 100 trees, depth 5, top 30. Written for `random_forest_utils` @ 8f3e508 (train/test split each iteration); fails with the HEAD helper (3 instead of 4 return values). Writes `random_forest/<experiment>.csv`. |
| `Figure3_AgNP/Compare_RandomForest_Morpheus.ipynb` | Fig 3B Venn (22 / 8 / 22) and the list of matching features | `feature_importance/morpheus/<experiment>.csv` and `feature_importance/random_forest/<experiment>.csv` (authors' own outputs, **not deposited**) | **(a)** Ag100; **(c)** Ag40 | The Morpheus lists came from the Morpheus web tool (no code, settings not recorded). We regenerate them with Morpheus's own JavaScript run headless (see `REPRODUCTION_CHECK.md`). |
| `Figure3_AgNP/Fold_change.ipynb` | Fig 3B bars (median treated − median negcon for the 8 matching features); Supp. Ag40 | same pyComBat AgNP file | **(a)** Ag100; **(c)** Ag40 | Feature lists are typed in (the paper's 8; 12 for Ag40). Relies on pandas 1.x dropping text columns in `groupby().median()`. |
| `Figure4_DILI/UMAP_Plots.ipynb` | Fig 4A (UMAP 3D by drug, size = dose), 4C (by DILI severity class), revision plots with Non-treated | `2022_06_07_DILI/concatenate/2023_2022_DILI_normalized_to_negcon_feature_selected_pycombat.csv` (5 plates, 261 wells, 456 features) | **(a)** with D4 (fit on Original (full), place subsets into it) | Drops Orphenadrine 1 µM, Lactose; `random_state=0` in each of the 100 UMAP runs. Subsets cover only the 3 imaged plates (D5). |
| `Figure4_DILI/HDBSCAN.ipynb` | Fig 4B (HDBSCAN on the 3D UMAP, min_samples 6, min_cluster_size 10), ARI / AMI vs compound; k-means aside | same 5-plate DILI file | **(a)** with D4 | Also drops Non-treated. Saved outputs give ARI 0.229, AMI 0.388, 81.8 % clustered: our exactness check. |

## Helper repository (`scripts_notebooks_fossa/`, broadinstitute/scripts_notebooks_fossa @ ed1ae52)

| Notebook / module | Role in the paper | Reads | Category | Notes |
|---|---|---|---|---|
| `profiles/cellprofiler/1_Samples_retrieval.ipynb` | Profiling step 1: per-cell table from each plate's SQLite (`SingleCells`), k-means representative cells (Figs 3E, 4D) | `backend/<batch>/<plate>/<plate>.sqlite` | profiling (A2 reference) | Interactive (file pickers). |
| `profiles/cellprofiler/1_Samples_retrieval_csv.ipynb`, `1_Samples_retrieval_database.ipynb` | Variants of step 1 for CSV / `.db` input | per-plate CSVs or `.db` (the 2023 DILI plates are `.db`) | profiling (A2 reference) | |
| `profiles/cellprofiler/2_AggAnnNormFeat.ipynb` + `profiles/generate_profiles.py` | Profiling steps 2–5: median per well, annotate, `mad_robustize` (epsilon 0) per plate to negcon (cell 24) **or** to all wells (cell 26), feature select (correlation, variance, drop NA, outliers 500), merge cell count | per-cell CSV, platemaps | profiling (A2 reference) | Order-dependent: both normalisation cells write `df_norm2`; the output file name records which ran (`..._normalized_negcon_...` vs `..._normalized_...`). |
| `pycombat_umap/apply_pycombat_visualize.ipynb` (cited in Methods), `pycombat_umap/pycombat.ipynb`, `combat_util.py` | pyComBat by plate (`pycombat_generator`), UMAP / t-SNE helpers used by every figure notebook | feature-selected profiles | profiling (A2 reference); helpers used by (a) notebooks | `pycombat_generator` builds the batch vector by plate in order of first appearance, so it assumes rows are grouped by plate. |
| `machine_learning/random_forest_iterations.ipynb` | Fig 4E/4F, random-forest half: each DILI drug (both doses; Orphenadrine 1 µM out) vs Lactose + Non-treated, target `Metadata_control_type`, 100 iterations, top 30 kept by `most_important_with_sd` (paper text: top 100) | 5-plate DILI pyComBat file | **(a)** (3 plates) | Saved outputs show it ran with the 8f3e508 helper ("Mean Testing Accuracy"). Writes `DILI_compounds_vs_negcon.csv`. |
| `machine_learning/feat_importance_plot.py` | Fig 4E/4F arithmetic (features per compartment / subgroup / channel, percentages, stacked bars) | lists of matching features | used by our 4E/4F notebook | **No deposited notebook calls it**: the 4E/4F notebook and the Morpheus outputs are not in either repository. |
| `machine_learning/random_forest.ipynb`, `machine_learning/hdbscan.ipynb` | Generic examples | another project (`2023_01_04_AgNPContinuousAcute`) / file picker | not a paper figure | Kept for completeness. |
| `individual_feature_and_statistics/Individual_Features_Statistics.ipynb` + `feat_stat.py` | Example of `feat_stat.plot_and_stat` (box plot per well + statannotations test; picks t-test or Mann–Whitney by a normality test) | another project | not a paper figure as deposited | Fig 3C/3D look like `plot_and_stat` output, but **no deposited notebook makes 3C/3D**. Paper text disagrees with itself: Fig 3 legend says independent t-test, Methods say Mann–Whitney for the AgNP assay. |
| `plot_map/plot_qvalue_map.ipynb` + `mean_ap_plot.py` | mAP plots (evalzoo/matric output); the mAP filter that drops Orphenadrine 1 µM | evalzoo results (**not deposited**) | **(c)** | evalzoo/matric outputs are not in the repositories or on the Gallery. |
| `correlation_dose/Dose_response.ipynb`, `correlation_matrix/utilitary.py`, `visualizations/UMAP_PCA_and_tSNE_with_sd.ipynb`, `statistics_example/RobustMad_Example.ipynb` | Generic examples on other projects (SLNplex, etc.) | other projects / file picker | not a paper figure | |
| `profiles/deepprofiler/*` | DeepProfiler variant | another project | not used | |

## Figures with no deposited notebook

| Figure | What exists | What we do |
|---|---|---|
| 3C, 3D (two features per well across doses, t-tests) | `feat_stat.plot_and_stat` (helper) | a small notebook of ours calling the authors' helper unchanged (`Fig3CD_statistics.ipynb`), clearly marked as ours |
| 4E, 4F (subgroup shares of the RF ∩ Morpheus features per drug) | RF notebook + `feat_importance_plot.py`; Morpheus outputs missing | a notebook of ours (`Fig4EF_feature_subgroups.ipynb`) that runs Morpheus headless and calls the authors' helper functions unchanged |
| Supp. S12 (AO-Red share per drug: amiodarone 52 %, lovastatin 90 %; amiodarone ∩ lovastatin 30 %) | same as 4E | numbers checked in `Fig4EF_feature_subgroups.ipynb` |
| 3E, 4D (representative cells by k-means) | `1_Samples_retrieval.ipynb` (per-cell) | not reproduced (images; outside this task) |

## Findings from running the notebooks (details in `REPRODUCTION_CHECK.md`)
- Fig 3B and `random_forest_iterations.ipynb` were run with `random_forest_utils` @ 8f3e508; the Fig 4E/4F
  percentages match the HEAD (ed1ae52) version of the same helper. Two helper versions are in play.
- `UMAP_Plots.ipynb` cells 11 and 15 use `dili_score_color=True`, which no published commit of
  `combat_util.py` supports: the severity-coloured UMAPs cannot be regenerated from the deposited code.
- The first four saved figures of `UMAP_Plots.ipynb` were made without the Non-treated wells, although the
  deposited `filter_out` keeps them.
