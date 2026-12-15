# cpg0036: does the authors' code, run by us on the published data, give the published numbers? (task A3)

Run 2026-12-13 on `lgl-juglab-11` (AMD, 4 cores), env `cpm-cpg0036` (`environment.yml`).
Each working copy in this folder is the authors' notebook with only its paths changed (and one
version fix, below), run top to bottom with `scripts/run_notebooks.sh`. Every notebook reads the
**published** inputs (Zenodo 14776021 `Profile_Analysis_Results/`, aggregated profiles from Zenodo
13309566), so each step is checked on its own, not on our previous step. Outputs went to
`/project/cell_paint_mono/downstream_reproduction/cpg0036/original_full/{results,revision_results}/`
(7.1 GB), figures stay inline in the notebooks.

Three checks:
1. **Printed outputs**: every number a cell printed in the authors' saved notebook vs what it prints
   now (`scripts/compare_cell_outputs.py`; full log `…/downstream_reproduction/cpg0036/logs/compare_cell_outputs.txt`).
2. **Files**: every CSV we wrote vs the published file of the same name (`scripts/compare_files.py`):
   same rows, same columns, largest numeric difference.
3. **Paper**: Table 1, Suppl_FeatureReduction tables, text values.

## Summary in plain words

- Everything that is **deterministic reproduces exactly** (difference 0.0, not just "close"):
  collecting the plates, the normalisation (31.8 million values per dataset), the consensus profiles,
  the feature reduction (same features kept at every site), cell counts, medians and MADs, toxic and
  low-activity lists, and the 492 features and consensus values behind Fig 3E.
- Numbers that come from **random sampling** differ a little each run, ours and the authors' alike:
  the authors' `utility_functions.py` draws its null distributions with Python's `random` without a
  seed. This moves percent replicating by up to 1.1 points, percent pairing by up to 2.4 points, and
  the number of non-replicating compounds by up to 3. Repeating the U2OS vs HepG2 pairing with 5 seeds
  gave 23.4 to 26.4 %; the published 25.9 % sits inside that range.
- **UMAP coordinates** do not reproduce (known): same data and versions, but a different machine gives
  a rotated / mirrored and slightly reshaped map. The neighbourhood structure is the same.
- Some analyses **cannot run at all**, because an input the authors used was never deposited (MOA
  annotation file, manual lasso-selected clusters, per-cell data).

## 1. Profiling chain (A2 reference)

| Step / file | Published | Ours | Result |
|---|---|---|---|
| `1_Collect` x 5: `*_raw.csv` (10,629 / 10,697 / 10,668 / 10,735 / 10,747 wells x 2,984 cols) | Zenodo `results/2024-08-05_*_raw.csv` | same shape, max abs diff **0.0** over ~31.8 M values each | **PASS** |
| `*_raw_missing_wells.csv` x 5, `*_raw_missing_compounds.csv` | published | identical | **PASS** |
| `2_Normalization` x 4 notebooks: `*_norm.csv` x 5 | published | max abs diff **0.0**; metadata columns in a different order (the authors' code builds the metadata list from a Python `set`, whose order changes between runs) | **PASS** |
| `*_norm_median_full.csv` x 5 (consensus over 4 replicates) | published | max abs diff **0.0** | **PASS** |
| Features kept by `feature_reduction`: FMP U2OS / FMP HepG2 / IMTM / MEDINA / USC | Suppl_FeatureReduction_*.txt: 738 / 654 / 630 / 575 / 627 (and every intermediate count) | 738 / 654 / 630 / 575 / 627; per-category tables printed identically; `*_Features.csv` identical | **PASS** |
| `*_norm_reduced_Median_Cell-Number.csv` (FMP; also revision versions) | published | max abs diff **0.0** | **PASS** |
| `ProfileViz/*.csv` x 6 (+ 3 revision) (input of Fig S4) | published | identical | **PASS** |
| `*_low-active.csv` x 5 (+2 revision) | published | identical | **PASS** |
| `*_non-replicating.csv` | U2OS 261, FMP HepG2 72, IMTM 89, MEDINA 104, USC 34 | 261, 74, 89, 104, 31 | PASS for 3, **DIFF** FMP HepG2 +2, USC −3 (random null) |
| `*_norm_reduced_filtered(_median).csv` | published | U2OS, IMTM, MEDINA: identical (diff 0.0); FMP HepG2 799 vs 801 rows, USC 602 vs 599 rows | **DIFF** only through the non-replicating list above |
| `*_toxic_all.csv` x 5 | published | identical (177 / 103 / 118 / 81 / 91) | **PASS** |

## 2. Paper Table 1

| | Median cells | MAD | Toxic | Low active | Non-replicating | After filtering |
|---|---|---|---|---|---|---|
| FMP U2OS paper | 691 | 91 | 177 | 690 | 261 | 1,339 |
| FMP U2OS ours | 691 | 91 | 177 | 690 | 261 | 1,339 |
| FMP HepG2 paper | 863 | 180 | 103 | 1,503 | 72 | 789 |
| FMP HepG2 ours | 863 | 180 | 103 | 1,503 | 74 | 787 |
| IMTM paper | 1,293 | 178 | 118 | 1,673 | 89 | 587 |
| IMTM ours | 1,293 | 178 | 118 | 1,673 | 89 | 587 |
| MEDINA paper | 1,659 | 347 | **80** | 1,542 | 104 | 741 |
| MEDINA ours | 1,659 | 347 | 81 | 1,542 | 104 | 741 |
| USC paper | 1,455 | 347 | **92** | 1,768 | 34 | 573 |
| USC ours | 1,455 | 347 | 91 | 1,768 | 31 | 576 |

- Median / MAD / low active: **PASS** everywhere.
- Non-replicating / after filtering: PASS or DIFF of 2–3 compounds, cause: unseeded random null (an
  earlier run of the IMTM notebook gave 87 / 589, the rerun 89 / 587 = published).
- **Toxic, MEDINA and USC: paper vs published file disagree** (not our code): the published
  `revision_results/2024-11-25_MEDINA_HepG2_toxic_all.csv` has 81 compounds and the USC one 91, and the
  authors' own stored notebook output says the same; Table 1 prints 80 and 92. We match the files.
  Cause not found (the Methods say compounds with no features count as toxic, but MEDINA and USC have
  0 missing compounds).

## 3. Figures

| Figure | Check | Result |
|---|---|---|
| **3A** (cell-number histograms, `CellNumber.ipynb` cell 27) | input columns identical to published; every printed value identical (13/13 cells) | **PASS** (same data, same plotting code) |
| **3B** (control box plots, cell 33) | as above | **PASS** |
| S1 (pairwise cell-count correlation, cell 44) | as above | **PASS** |
| **3E** (`cross_site_comparison.ipynb`) | features after reduction on the 4 combined sites: **492** (paper code) = ours, every intermediate count identical (2977 → 2786 → 1819 → 492); consensus table identical (e.g. B1001 DMSO cell counts 925.5 / 1374 / 1743.5 / 1368) | **PASS** |
| 3E UMAP coordinates | authors print B1001 DMSO FMP at (10.65, −8.03); ours (−11.64, 7.35): mirrored and rotated, the same result the earlier work got on this machine (`microsplit_figure_reproductions/cpg0036_eu_os_bioactives/all_sites_comparison/`, fixed there by one similarity transform) | **DIFF** (machine-dependent UMAP optimisation) |
| 5A–F, S11, 6C–E (UMAP CSVs `revision_results/*_FMP_<line>_UMAP.csv`) | all rows and annotation columns identical; coordinates: after the best rotation/mirror/scale (Procrustes) 96.5 % (HepG2) and 93.3 % (U2OS) of the layout matches; 58 % of each point's 10 nearest neighbours are the same | **DIFF** (same cause) |
| S6, S7, S13 (per-site UMAPs, `Batch_QCViz`, `UMAP_Viz_<site>`) | all printed values identical; coordinates not saved by the authors | PASS for inputs; coordinates as above |
| 3C (percent replicating vs matching) | values are typed by hand in `Percent_Rep_Match.ipynb`: 83.7 / 91.6 / 86.8 / 87.7 / 94.4. Ours from `3_Feature-Selection_*`: 83.7 / 91.4 / 86.8 / 87.7 / 94.9 | replicating: PASS for 3, DIFF ≤ 0.5 points for 2 (random null). Matching: **cannot run** (MOA file missing) |
| 3D, S8A–F (percent pairing across sites, after filtering) | paper text 54–68 %; authors' notebook 68.3 / 56.9 / 54.9 / 54.1 / 57.5 / 64.1; ours 69.2 / 57.1 / 55.7 / 55.2 / 55.1 / 64.5 | **DIFF** ≤ 2.4 points (random null) |
| Pairing before filtering (cross_site cells 23–28) | 34.9 / 31.0 / 30.5 / 31.2 / 28.2 / 29.1 vs ours 35.1 / 31.0 / 30.8 / 30.5 / 28.4 / 29.3 | DIFF ≤ 0.7 points (random null) |
| Percent replicating, HepG2 sites in cross_site | 89.7 vs ours 89.5 (FMP); others printed identical | DIFF 0.2 (random) |
| 3D, S8G–L (percent matching across sites, 46–70 %) | needs `2022-05-13_MOA_Broad.csv` | **cannot run** (not deposited) |
| S5A–E (percent replicating after filters) | see 3C | as 3C |
| S5F–J (`Percent_Matching.ipynb`) | needs the MOA file | **cannot run** |
| 4A (feature overlap), 4B (toxic overlap), 4C, 4D | Venn inputs: feature lists, toxic and low-active lists identical; non-replicating as above | PASS (4A–4C), 4D DIFF of 2 compounds |
| **4E** (percent pairing U2OS vs HepG2, `Analysis_FMP/4_Comparison_Cell_Lines`) | authors 25.9 % (threshold 0.425); ours 23.9 % (0.430); 5 seeded repeats 23.4–26.4 % | **DIFF**, inside the random spread; needed one version fix (below) |
| S10A (`Revision/…/4_Comparison_Cell_Lines`) | authors 21.6 %, ours 21.8 % | DIFF 0.2 (random) |
| S10B, Suppl Table 5 | combined feature selection 624 features (= authors); pairing compounds 135 vs 134, annotated table 1,925 vs 1,847 rows | PASS / DIFF (random) |
| `UMAP_Viz_AcrossCellLines` cell 29 | authors read 129 pairing compounds, ours 134 | **DIFF, file choice**: the notebook loads the newest `*_EOS_Pairing_Compouds.csv`; the published folder also holds a later file (2025-01-22, 134 rows) written after the authors ran this notebook (they read the 2024-11-29 one, 129 rows) |
| `QC_Correlation_Controls.pdf` (`Correlation_PosControls`) | all printed values identical | PASS (inputs) |
| Fig 1A–D, Suppl Tables 1–2 (`Characterize_Bioactive`) | `*_GTOPDB_numbers.csv`, `*_Reactome_numbers.csv` identical to published; the authors' saved notebook stopped with a KeyboardInterrupt in cell 39, ours ran through | **PASS** |
| S12 (`Nocodazole_Compounds*.ipynb`) | needs `compound_analysis/<line>_nocodazole_cluster.csv`, made by an interactive lasso selection (Zenodo `Tubulin_U2OS.ipynb`) and never deposited | **cannot run** past cell 3; the cells that do run match (e.g. 0.7831 correlation) |
| `Annot_file.ipynb` (makes the MOA file) | inputs (`Repurposing_Hub_export.txt`, `EUOS_pdid.csv`, `pd_export_02_2024_…csv`) not deposited | **cannot run** |
| Table 2 (dead cells) | per-cell data, no notebook | **not reproducible** |

## 4. Changes made to the authors' notebooks

Path changes only (each marked `# CellPaintMONO:` with the original line kept), made by
`scripts/make_working_copies.py`:
- `parent_directory` → the published `Profile_Analysis_Results/`; `data_path` → the published
  aggregated profiles; `save_path` / `output_path` → our folder on `/project`; `figure_path` → a
  temporary folder that was deleted after the runs; `sys.path.append` → `original_notebooks/` (the
  authors' `utility_functions.py` of the same commit).
- `UMAP_Viz_<site>.ipynb` and `UMAP_Viz_AcrossCellLines.ipynb` read some inputs from their own output
  folder (`output_path`); these reads now point to the published `revision_results/`.

One **version fix** (`Analysis_FMP/4_Comparison_Cell_Lines.ipynb`, cells 18–19): the notebook was
written for an older `utility_functions.py` (commit d5e198b). At 3e2c351
`correlation_between_modalities` / `null_correlation_between_modalities` take an extra `option`
argument, so the notebook stops with a `TypeError`. We pass `"cell_line"`, which is exactly what the
old version did (it always selected by `Metadata_Cell_type`).

Set-up (not a code change): the output folders need `ProfileViz/` sub-folders, as in the authors'
project; the first run of the FMP and IMTM `3_Feature-Selection` notebooks failed there and was rerun.

## 5. Things to know for the three-way comparison

- The authors' glob-and-newest-file loading (`max(..., key=os.path.getctime)`) depends on file
  creation times, not on the date in the name. In the published folder every pattern has one match
  except `*_EOS_Pairing_Compouds.csv` (see above).
- Random nulls: to compare series fairly, the same seed should be set before each series (a
  CellPaintMONO-side `random.seed(...)` before calling the authors' functions, not a change inside them),
  or the spread over seeds reported.
- UMAP: fit on Original (full) and project the subsets (decision D4); our own full-data fit is the
  reference, rotated to the paper only for display.
