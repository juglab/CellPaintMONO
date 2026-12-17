# cpg0029: re-running the authors' notebooks on the published data (task A3)

Date: 2026-12-13. Authors' repository `2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis` @ `6ea5d2a`
(pristine copies in `original_notebooks/`). Paper: Sivagurunathan et al. 2025, SLAS Discovery 36, 100268.

**Short answer:** every paper figure that the notebooks make from the 48 h fixed plates and the early
time points (Fig 4A/B, 5A/B, 6, 7, 8, Supp Fig 2, 4, 5, 6, 7, 9, Supp Table 2) comes out the same as the
authors' saved figures and published result files, to the last digit (largest difference 2e-16).
One figure differs: **Supp Fig 3 (fraction retrieved)**, by up to 4.4 percentage points (4 of 90
compounds), because it reads older result files whose p-values we do not get exactly (see 3.2).

## 1. What was run

- Environment `cpm-cpg0029` (`environment.yml`): Python 3.13, copairs 0.5.1, pandas 2.2.3,
  matplotlib 3.10, plotly 6.0, duckdb 1.2.1, pycytominer 1.1.0. Why each version: see the header of
  `environment.yml`.
- Input: the published profiles (Gallery `cpg0029-chroma-pilot/workspace/profiles/...`; the
  authors' repo copies are byte-identical, checked by md5), plus the files that exist only in the
  authors' repo (BR00122249 `_wo_phasefeatures`, the early-time-point profiles). See `DATA.md`.
- Working copies: `examples/cpg0029/<name>.ipynb` (14 from `notebooks/`) and
  `examples/cpg0029/repo_root/<name>.ipynb` (3 from the repo root), made by `make_working_copies.py`,
  run by `run_working_copies.sh` (order and logs in
  `/project/cell_paint_mono/downstream_reproduction/cpg0029/run_all.log` and `logs/`).
- Outputs (CSV) written to `/project/cell_paint_mono/downstream_reproduction/cpg0029/original_full/`
  (`UpdatedCopairsVersion/` for the `notebooks/` copies, `analysis_redo/` for `Analysis_redo.ipynb`,
  `repo_root_notebooks/` for the other two root notebooks). The authors' code writes its results next
  to its input files, so the inputs were copied there (read-only).
- Figures stay inline in the executed notebooks; none saved to `/project`.

### Changes made to the authors' code

Only file paths, each marked `# CellPaintMONO: data path changed (was ...)` (17 notebooks, 398 marked lines,
plus 3 lines in each of the two `utils.py`). Path changes that are more than a new folder:

| Change | Why |
|---|---|
| `..._Aggregate_Result_...` read as `..._Aggregate_result_...` (early-time-point notebooks) | the file on disk is spelled with a lower-case `r`; worked on the authors' Windows/Mac disks, which ignore case |
| Root `utils.py` MoA table: `copairs_csv/UpdatedCopairsVersion/LC00009948_MoA_Common_Names.csv` read from `copairs_csv/` | the file is not in `UpdatedCopairsVersion/` in the repo |
| `saguaro_48h_fixedcell_data_normalized_negcon_wo_phasefeatures_wo_DNAfeatures.csv` (name the root notebooks read) made as a copy of the repo's `saguaro_48h_fixedcell_data_normalized_negcon_wo_phasefeat_wo_DNAfeat.csv` | the repo only has the shortened name; the bytes are the same as `saguaro_48h_fixedcell_negconnorm_woDNAandphasefeat.csv` |
| The early-time-point notebooks' `_wrt_Treatment` / `_wrt_Control` inputs read from our `Analysis_redo` re-run output | these files are made by `Analysis_redo.ipynb`, not by the notebook that reads them |
| `Figures_for_the_poster.ipynb` runs before `EarlyTimepointResults.ipynb` | `EarlyTimepointResults` has its `to_csv` lines commented out and reads the files the poster notebook writes |

No other code change. Environment-only fixes: duckdb 2.x breaks `import copairs` 0.5.1, so duckdb
1.2.1; pycytominer 1.7.x stops in `Analysis_redo` with "Input X contains infinity", so 1.1.0 (see 4).

## 2. Per figure / number

"Saved figure" = the data inside the authors' saved Plotly output in the pristine notebook, compared
trace by trace with ours (`compare_figures.py`). "Published file" = the result CSVs in the authors'
`copairs_csv/UpdatedCopairsVersion/` (`compare_to_published.py`, table in
`original_full/comparison_to_published.csv`). Paper numbers recomputed by `figure_numbers.py`.

| Paper item | Notebook | Published vs ours | Result |
|---|---|---|---|
| Fig 4A (activity mAP violins, 5 dye sets) | `PhenotypicActivity` | saved figure: max diff 0; result files (5 plates): mAP, p, corrected p max diff 1e-16. Medians 1.00 / 0.98 / 0.87 / 0.82 / 0.66 (Std CP, +MitoBrilliant, +Phenovue 400LS, Std CP after ChromaLive, ChromaLive); paper text "0.66 to 1" | PASS |
| Fig 4B (mAP by MoA, marker = cell count) | `PhenotypicActivity` | saved figure: max diff 0. Cell count range 40 to 4882; paper legend 40 / 4882 | PASS |
| Fig 5A (distinctiveness violins) | `PhenotypicDistinctiveness` | saved figure: max diff 0; result files identical. Medians 0.36 / 0.37 / 0.46 / 0.32 / 0.26; paper text "0.25 to 0.45" | PASS (paper rounds the top value 0.457 to 0.45; the published files give the same 0.457) |
| Fig 5B | `PhenotypicDistinctiveness` | saved figure: max diff 0 | PASS |
| Supp Fig 9 (sister compounds kept) | `PhenotypicDistinctiveness_siscpds_noteliminated_supplementary` | saved figures (3): max diff 0. Result files: mAP identical; p-values differ by up to 0.0086 (see 3.2); 0 to 2 compounds per plate change significance, not shown in the figure | PASS (figure); p-values DIFF |
| Supp Fig 2 / Supp Fig 4 (mAP of each compound, 90 panels) | `mAP_of_individual_compounds`, `..._PhenotypicDistinctiveness` | saved figures: max diff 0 | PASS |
| Fig 8 (r² Standard CP vs other sets) | `ComparisonOfDyeSets` | saved figures (4): max diff 1e-16. r² 0.835 and 0.560 (notebook 0.835022 / 0.559617); paper 0.835 / 0.559 | PASS (paper truncates 0.5596) |
| Supp Fig 7 (r²) | `ComparisonOfDyeSets_supplementary` | saved figures (12): max diff 2e-16. Activity 0.856, 0.822, 0.423; distinctiveness 0.727, 0.727, 0.302; paper ">0.8", ">0.7", 0.422, 0.302 | PASS |
| Supp Table 2 (cell counts per well) | `Cellcounts_supplementary` | our `cell_counts_all.csv` vs repo `Supplemental_Table_2.csv`: 384 wells, max diff 0 | PASS |
| Fig 6 / Fig 7 / Supp Fig 5, 6 (early time points) | 4 `*_EarlyTimePoint` notebooks | saved figures: max diff 0; all 20 result files identical. ChromaLive activity medians 0.41 (4 h), 0.53 (24 h), 0.65 (48 h, no DNA features); paper 0.41 / 0.53 / 0.64 | PASS (paper says 0.64 for 0.648; the published file gives the same 0.648) |
| **Supp Fig 3** (fraction retrieved at p 0.05 / 0.01 / 0.005 / 0.001) | `FractionRetreived` | activity panel: max diff 4.4 points (e.g. Phenovue 400LS at 0.005: 58.9 % saved vs 54.4 % ours); distinctiveness panel: max diff 2.2 points (ChromaLive at 0.05: 76.7 % saved vs 78.9 % ours) | **DIFF**, cause below |

### Supp Fig 3, why it differs

- Activity panel: it reads the `_wrt_Control_woNAN` aggregate files that `Analysis_redo.ipynb` makes
  (not the Fig 4 files). Computed from the **published** `_wrt_Control_woNAN` files, the panel matches
  the repo's `fraction_retreived.csv` exactly (diff 0). Our re-run of those files has the same mAP
  but slightly different p-values (3.2), and a few compounds near the cut-offs move.
- Distinctiveness panel: it reads the Fig 5 `_Distinctiveness` files, which we reproduce exactly.
  Our panel is what those published files give (ChromaLive 78.9 % at 0.05). The authors' saved figure
  (76.7 %) and the repo's `fraction_retrieved_trmt.csv` (max diff 6.7 points from ours) do **not**
  match the published `_Distinctiveness` files: they were made from an earlier version of those files.
- Which version is in the paper's Supp Fig 3 was not checked against the printed figure.

## 3. All result CSVs (152 pairs)

78 of the files our run makes have a same-named published file and match to 1e-9 or better
(44 from `notebooks/`, 21 from `Analysis_redo`, 13 from the root notebooks). This includes all
Fig 4/5/6/7 inputs. The rest:

### 3.1 Files with no published twin (14)
The authors' file names were shortened in the repo (e.g. `..._wo_phase_..._not_excluding_siscpds.csv`,
`..._wo_phasefeat_Agg_result_..._wrt_Treat_woNAN_wo_siscpd_updated.csv`), so the script could not pair
them. Hand check of the BR00122249 `Distinctiveness_not_excluding_siscpds` aggregate: mAP identical,
p max diff 0.0073, 2 compounds change significance.

### 3.2 Same mAP, different p-values (older `wrt_*` files, siscpds files)
Files: `_wrt_Control_woNAN`, `_wrt_Treatment_woNAN`, `_wrt_Treatment_woNAN_null` (Analysis_redo and root
notebooks), the early-time-point `_wrt_Control` / `_wrt_Treatment`, and
`_Distinctiveness_not_excluding_siscpds`. mAP is identical in all of them; p-values differ by at most
0.011 (corrected p at most 0.014), and 0 to 4 compounds per file change significance at 0.05.
All use `null_size=10000, seed=2`. Re-running with copairs **0.4.1** (the version printed in
Analysis_redo) gives exactly our 0.5.1 numbers (two plates checked), so the copairs version is not the
cause. The published files were probably made with an earlier copairs or with other settings for the
random null; **cause not found**. The newer Fig 4/5/6/7 files (same seed) match exactly.

### 3.3 PCA files (Analysis_redo, exploratory, not in the paper)
`<plate>_normalized_negcon_pc_*`: mAP differs by up to 0.042, p by up to 0.075. These use PCA on the
profiles; the PCA output is not stored, so we cannot tell whether the PCA itself differs (sklearn
version). Two published files (`BR00122250_..._pc_..._wrt_Treatment_woNAN`, `BR00122249_..._pc_...`) have
3 extra empty rows (94 vs 91 rows).

## 4. pycytominer version (question from the main session)

Not stated anywhere (notebooks, README, paper). What the data says:

- The phase rule in `Analysis_redo` (drop every "Phase" column from BR00122249 `_normalized_negcon`,
  then `feature_select` with variance, correlation, NA and blocklist) was re-run with several versions
  and compared with the published `BR00122249_normalized_feature_select_negcon_batch_wo_phasefeatures.csv`
  (1638 features):
  - 0.2.0 (all operations see all features, the union is dropped): 1637 features, missing
    `Cytoplasm_RadialDistribution_MeanFrac_Brightfield_4of4`.
  - 1.0.1, 1.1.0, 1.2.x, 1.4.0, 1.6.1 (operations one after another): 1638 features, with 3 swaps
    (ours keep `Cells_AreaShape_BoundingBoxMaximum_X`, `Cells_Neighbors_AngleBetweenNeighbors_Adjacent`,
    `Cells_Neighbors_FirstClosestDistance_10`; published keep `Cytoplasm_AreaShape_BoundingBoxMaximum_X`,
    `Cells_Neighbors_AngleBetweenNeighbors_10`, `Cells_Neighbors_FirstClosestDistance_Adjacent`). Each
    swapped pair has identical values in every well, so which one is kept cannot change any result.
    All shared values identical.
  - 1.7.0, 1.7.1: stop with "Input X contains infinity".
  - **So the authors used a pycytominer 1.x release before 1.7** for the phase rule. The tie-break
    between identical columns differs from every version we tried (cause unknown, maybe column order).
- The Gallery `_normalized_feature_select_negcon_batch` files (made by the profiling recipe, not by
  these notebooks): **remade exactly in A2** (updated 2026-12-16). With the authors' recipe config
  (`configs/profiling/cpg0029/cpg0029.yml`, their Batch1 config) in their pycytominer (commit
  36241269), batch-level selection gives the same features in the same order (676 / 676 / 703 / 590 /
  617) and every value difference 0, no blank mismatches (`a2/fs_*`, re-checked on 2026-12-16). The
  earlier attempt here (default four operations in 0.2.0 / 1.x, about 2,000 features kept) did not use
  the recipe's settings; that note is superseded. The check starts from the published
  `_normalized_negcon`, so it does not test aggregation or normalisation (aggregation checked on
  BR00122250: values to 1.3e-5 relative).
- The plain `BR00122249_normalized_negcon_wo_phasefeatures.csv` (phase columns dropped, no selection)
  is reproduced exactly by `Analysis_redo` (same columns in the same order, diff 0).

## 5. Errors left in the executed notebooks (authors' code, not fixed)

| Notebook | Error | Cause |
|---|---|---|
| `repo_root/Analysis_redo` cells 95, 96, 99, 103, 104 | `run_pipeline` / `copairs_batches` not defined, then follow-on errors | the functions are not defined anywhere in the notebook; the saved outputs come from an earlier session (execution counts 232, 275, 60 out of order). Exploratory, not in the paper |
| `Cellcounts_supplementary` cells 18, 19 | `KeyError: 'CP + MitoBrilliant'` | cell 11 drops that column; the authors ran cells 18/19 before cell 11 (saved output: min 42, max 4882, which match the published file) |
| `Subset` cells 6, 7 | `TypeError: ... unexpected keyword argument 'mAP'` | the notebook calls the root `utils.py` signature (`mAP='Control'`) but imports `notebooks/utils.py`. For a talk, not in the paper |

## 6. Where paper, code and files disagree

- **DMSO in the activity mAP:** the paper says DMSO wells are left out of the mAP calculation. The
  activity code (`notebooks/utils.py`, `neg_diffby=['Metadata_control_type']`) keeps them; the
  aggregate files have 91 rows, one of them `control` (the DMSO group). Fig 4A violins include that row.
- **copairs version:** `claude/` metadata says copairs 0.5.4; the notebooks print 0.5.1 (Mac), 0.5.0
  (Windows), 0.4.1 (Analysis_redo, Subset).
- **Supp Fig 3:** activity panel reads the older `wrt_Control_woNAN` files, not the Fig 4 files; the
  saved distinctiveness panel and `fraction_retrieved_trmt.csv` do not match the published
  `_Distinctiveness` files (section 2).
- **Index column used as a feature:** the `_wo_phasefeatures` CSVs were written with the pandas index,
  so an `Unnamed: 0` column (the row number) is passed to copairs as a feature in every run that reads
  them (BR00122249 48 h, early time points). Authors' behaviour, kept.
- **Paper rounding:** distinctiveness top median 0.457 given as 0.45; ChromaLive 48 h median 0.648 given
  as 0.64; Fig 8 r² 0.5596 given as 0.559. Same values come from the published files.
- **File names:** early-time-point notebooks read `Aggregate_Result` (file is `Aggregate_result`);
  root `utils.py` reads the MoA table from a folder where it is not; root notebooks read a saguaro file
  name that is not in the repo (section 1).
