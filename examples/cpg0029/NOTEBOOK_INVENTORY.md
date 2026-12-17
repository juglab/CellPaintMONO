# cpg0029: inventory of the authors' analysis notebooks (task C0)

Repository `broadinstitute/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis` @ `6ea5d2a`
(pristine copies in `original_notebooks/`, see `original_notebooks/SOURCE.md`).
Paper: Sivagurunathan et al. 2025, SLAS Discovery 36, 100268.

There is **no profiling notebook** in the repository: the per-well profiles
(`_normalized_negcon`, `_normalized_feature_select_negcon_batch`) come from the Broad
profiling recipe and are on the Gallery. The only profiling step done in a notebook is the
**phase rule** for BR00122249 (and for the 4 h / 24 h plates): drop every column with
"Phase" in its name from `_normalized_negcon`, then re-run pycytominer `feature_select`
(`Analysis_redo.ipynb` cells 7–14; `utils.phase_removal_and_feature_selection`). That is the
A2 reference for this dataset.

pycytominer version: not stated anywhere. From re-running the phase rule (see
`REPRODUCTION_CHECK.md`), the authors used a 1.x release before 1.7 (1.0.1 to 1.6.1 give their file
up to 3 swaps between identical columns; 0.2.0 drops one extra feature; 1.7.x stops with an error).
The Gallery `_normalized_feature_select_negcon_batch` files themselves are remade exactly by the
authors' recipe config in their pycytominer (36241269), selection over the whole batch (same
features in the same order, values identical; A2, `REPRODUCTION_CHECK.md` section 4, updated
2026-12-16). The default feature_select settings do not remake them (about 2,000 features kept).

Categories: **(a)** runs on our subsets; **(b)** runs, but the subset is too small or the code
assumes the full plate; **(c)** needs data the subsets do not have (4 h / 24 h live plates).

Our subsets: one plate per dye set, 30 of the 90 compounds (all 4 wells each) + 12 of the
24 DMSO wells, 4 of 9 sites per well (132 wells; BR00122246 131, see `DATA.md`).

## Paper figures

| Notebook (`notebooks/`) | Paper figure / table | Reads | Writes | copairs in saved output | Cat. |
|---|---|---|---|---|---|
| `PhenotypicActivity.ipynb` | **Fig 4A** (violins, `copairs_batches_newerversion`), **Fig 4B** (mAP per compound by MoA, marker = mean cell count / 100, `cell_count_norm_colorscheme`) | 4 × `<plate>_normalized_feature_select_negcon_batch.csv` + `BR00122249_normalized_feature_select_negcon_batch_wo_phasefeatures.csv`; `LC00009948_MoA_Common_Names.csv` | `*_Result_NegconNorm_mAP_PhenotypicActivity.csv`, `*_Aggregate_result_NegconNorm_mAP_PhenotypicActivity.csv` | 0.5.1 (Mac, Python 3.13.2) | a |
| `PhenotypicDistinctiveness.ipynb` | **Fig 5A**, **Fig 5B** | same profiles | `*_mAP_Distinctiveness.csv` (Result, Aggregate) | 0.5.0 shown (Windows env), but the run cells show the Mac paths | a |
| `PhenotypicDistinctiveness_siscpds_noteliminated_supplementary.ipynb` | **Supp Fig 9** (with vs without same-MoA compounds as negatives) | same profiles | `*_mAP_Distinctiveness.csv`, `*_mAP_Distinctiveness_not_excluding_siscpds.csv` | 0.5.0 | a |
| `mAP_of_individual_compounds.ipynb` | **Supp Fig 2** (activity, one panel per MoA, 10 × 5 grid) | the Fig 4 Result + Aggregate CSVs | – | 0.5.0 | b (grid hard-coded for 47 MoAs) |
| `mAP_of_individual_compounds_PhenotypicDistinctiveness.ipynb` | **Supp Fig 4** (distinctiveness per MoA) | the Fig 5 CSVs | – | 0.5.0 | b (same) |
| `FractionRetreived.ipynb` | **Supp Fig 3** (% compounds with BH-corrected p below 0.05 / 0.01 / 0.005 / 0.001) | activity: `*_Aggregate_result_NegconNorm_mAP_wrt_Control_woNAN.csv` (made by `Analysis_redo.ipynb`, older function); distinctiveness: `*_Aggregate_result_NegconNorm_mAP_Distinctiveness.csv` | – (repo has `fraction_retreived.csv`, `fraction_retrieved_trmt.csv`) | 0.5.0 | b (`different_threshold_metric` divides by a hard-coded 90 compounds) |
| `ComparisonOfDyeSets.ipynb` | **Fig 8A/8B** (Standard CP vs Standard CP after ChromaLive, scatter + OLS trend line; paper r² 0.835 activity, 0.559 distinctiveness) | Fig 4 / Fig 5 CSVs | – | 0.5.0 | a |
| `ComparisonOfDyeSets_supplementary.ipynb` | **Supp Fig 7A–F** (Standard CP vs each other dye set; paper r² > 0.8, > 0.7, 0.422, 0.302) | Fig 4 / Fig 5 CSVs | – | 0.5.1 | a |
| `Cellcounts_supplementary.ipynb` | **Supp Table 2** (cell count per well and plate; repo file `Supplemental_Table_2.csv`) and plate heat maps (not in the paper) | the 5 feature-selected profiles (`Metadata_Count_Cells`) | `cell_counts.csv`, `cell_counts_plate46.csv`, `cell_counts_all.csv` | 0.5.1 | b (reshapes to a 16 × 24 plate; needs all 384 wells) |
| `PhenotypicActivity_EarlyTimePoint.ipynb` | **Fig 6A/6B** (ChromaLive ± DRAQ7/Cas3/7 at 4 h, 24 h, 48 h without DNA features) | Gallery `_normalized_negcon` of the 4 h / 24 h plates; `BR00122249_normalized_negcon_wo_phasefeatures.csv` | `*_wo_phasefeatures.csv` (4 h / 24 h), `saguaro_48h_fixedcell_negconnorm_woDNAandphasefeat.csv`, `*_PhenotypicActivity_earlytimepoint.csv` | 0.5.1 | c |
| `PhenotypicDistinctiveness_EarlyTimePoint.ipynb` | **Fig 7A/7B** | the files the notebook above writes | `*_Distinctiveness_earlytimepoint.csv` | 0.5.1 | c |
| `mAP_of_individual_compounds_EarlyTimePoint.ipynb` | **Supp Fig 5** | Fig 6 CSVs | – | 0.5.0 | c |
| `mAP_of_individual_compounds_EarlyTimePoint_PhenotypicDistinctiveness.ipynb` | **Supp Fig 6** | Fig 7 CSVs | – | 0.5.0 | c |

Figures without a notebook: Fig 1–3 (schematic, images), Supp Fig 1 (plate layout),
Supp Fig 8 (Cellpose model for the 4 h / 24 h plates), Supp Table 1 (`Supplemental_Table_1.txt`).

## Other notebooks (not in the paper)

| Notebook | What it does | Cat. |
|---|---|---|
| `Analysis_redo.ipynb` (root, 200 cells, run out of order; copairs 0.4.1 = commit `de37b93`) | **Phase rule for BR00122249** (cells 7–14 → `BR00122249_normalized_negcon_wo_phasefeatures.csv`, `..._feature_select_negcon_batch_wo_phasefeatures.csv`, the file Fig 4/5 read); older copairs runs "wrt_Control" / "wrt_Treatment" (`_woNAN` CSVs, read by `FractionRetreived.ipynb`); PCA (150 PCs) + copairs on PCs; MoA plots; Wilcoxon tests; early-time-point exploration; "Plots to mail Gupta lab" | phase rule: a; rest: exploratory, early part c |
| `notebooks/Subset.ipynb` | activity mAP on 3 plates (Standard CP, CP after ChromaLive, ChromaLive) for a talk | a, but calls `copairs_batches_newerversion(..., mAP='Control')`, the signature of the **root** `utils.py`; with `notebooks/utils.py` it raises `TypeError` |
| `EarlyTimepointResults.ipynb` (root) | early time points, copairs inside the notebook, results not written (`to_csv` commented out) | c |
| `Figures_for_the_poster.ipynb` (root) | poster versions of Fig 4/5/6 with the root `utils.py` (`_wrt_Control_woNAN` naming) | a (48 h part) / c (early part) |

## Two `utils.py`

`notebooks/utils.py` (used by every paper notebook) and the older root `utils.py`
(used by the root notebooks) differ in `copairs_batches_newerversion`:
the root version takes `mAP='Control'|'Treatment'` and sets `neg_diffby` to the control flag or
to the compound, keeps DMSO in the distinctiveness run, and writes `_wrt_<mAP>_woNAN` files;
the `notebooks/` version takes `negdiffby_parameters` and drops DMSO wells unless
`Metadata_control_type` is in `neg_diffby`, and writes `_<filename>` files.
