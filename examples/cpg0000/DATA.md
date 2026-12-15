# cpg0000: where the data for the three series are

Batch `2020_11_04_CPJUMP1` only. 384-well plates, **9 fields per well** imaged.

## (i) Original (full): the published per-well profiles

`/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods/profiles/2020_11_04_CPJUMP1/<plate>/`
(also reachable as `claude/cpg0000-jump-pilot/analyses/from_raw/published_Chandrasekaran2024/profiles/`).

- 51 plates (40 primary + 11 secondary: density 80/120 %, Cas9 compound plates, antibiotics),
  all 384 wells, all 9 fields per well (median over all cells of the well, from the backend step).
- 7 files per plate: `<plate>.csv.gz` (per-well median, not annotated), `_augmented`, `_normalized`,
  `_normalized_negcon`, `_normalized_feature_select_batch`, `_normalized_feature_select_negcon_batch`,
  `_spherized`. Every figure reads `*_normalized_feature_select_negcon_batch.csv.gz`.
- All 357 files match the sha256 in the Git LFS pointers of commit 56845c7 (checked 2026-12-13).
- `*_normalized_feature_select_negcon_batch` has the **same 904 features on all 51 plates**: feature
  selection was run once over the whole batch (both cell lines, primary and secondary plates together),
  as `level: batch` in `config_files/config_compounds_crispr_orf_feature_select.yml` says. (The plan's C2
  line says "across the 20 plates per cell line"; the published files show all 51 plates together.)
- Which plates the figures use: `benchmark/output/experiment-metadata.tsv` (density 100, no
  antibiotics, no Cas9 compound plates = the 40 primary plates, 20 per cell line).
- Published figure source tables: `benchmark/output/for_paper/` at commit 56845c7 (`git show HEAD:...`).
  The working-tree copies of `Figure_5a_source.csv` and `Figure_5b_source.csv` were regenerated on
  2026-03-31 and are not the published files; note that the `claude/.../figure_source_tables` link points
  at the working tree.

## (ii) Original (subset): our CellProfiler on the raw test FOVs

Catalog: `cpg0000-jump-pilot/analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052`
→ `/project/cell_paint_mono/cellprofiler_runs/original/cpg0000/<design>/<cell line>/<plate dir>/merged/`
(`Image.csv`, `Cells.csv`, `Cytoplasm.csv`, `Nuclei.csv`, `Experiment.csv`, `merge_report.json`, `DONE`).

## (iii) MicroSplit (subset): our CellProfiler on the `mmse` predictions

Catalog: `cpg0000-jump-pilot/analyses/from_20261124_<design>_<cell line>_test__microsplit_<design>_<cell line>/mmse/20261203_cellpaintmono_float32_a60e052`
→ `/project/cell_paint_mono/cellprofiler_runs/mmse/cpg0000/<design>/<cell line>/<plate dir>/merged/` (same files).

## Coverage of the subsets (counted from the merged `Image.csv` files, 2026-12-13)

Each design and cell line: the 20 primary plates of that cell line, **fields 3 and 7 only (2 of 9)**,
8 fixed negcon well positions per plate. Every plate has `merged/DONE` in both series.

| Design, cell line | Wells | Test FOVs (manifest) | FOVs in Original (subset) | FOVs in MicroSplit (subset) | Perturbations (compound / CRISPR / ORF) |
|---|---|---|---|---|---|
| gene_subset A549 | 368 | 736 | 736 | 736 | 11 / 10 / 5 |
| gene_subset U2OS | 368 | 736 | 735 | 736 | 11 / 10 / 5 |
| random_wells A549 | 408 | 816 | 816 | 816 | 13 / 12 / 6 |
| random_wells U2OS | 408 | 816 | 816 | 816 | 13 / 12 / 6 |

Wells per modality (both cell lines): gene_subset 152 compound, 144 CRISPR, 72 ORF; random_wells 168, 160, 80.
gene_subset genes: ATM, GPR119, LPAR1, PNLIP, VEGFA. (The task note's 1,036 and 1,116 FOVs include the
300 training FOVs; the test sets are 736 and 816.)

**Excluded FOVs** (`claude/cpg0000-jump-pilot/data_for_unmixing/gene_subset_U2OS_test/excluded_fovs.csv`):
BR00116995 I07 site 3 and C03 site 7. They are still rows in the merged `Image.csv`: Original (subset)
has C03 s7 (0 cells; I07 s3 is absent), MicroSplit (subset) has both (0 cells each). They hold no cells, but
the reader must drop them in both series so the FOV counts match (735 → 734 and 736 → 734).

Cell counts are 2/9 of a full well at most: e.g. gene_subset A549 has 97,122 cells (Original subset)
and 97,973 (MicroSplit subset) over 368 wells.

## Published per-cell data (for the A2 profiling check)

- Downloaded by the main session (task A1/A2):
  `/project/cell_paint_mono/downstream_reproduction/cpg0000/published_backend/BR00116991/BR00116991.sqlite`
  (23.5 GB) and `BR00116991.csv` (the backend's per-well aggregate, 384 wells).
- The other plates' SQLite files are only on the Gallery
  (`s3://cellpainting-gallery/cpg0000-jump-pilot/source_4/workspace/backend/2020_11_04_CPJUMP1/`).

## Our outputs (this agent)

- `/project/cell_paint_mono/downstream_reproduction/cpg0000/original_full/output/`: tables written by the
  working-copy notebooks run on the published profiles (A3); `logs/` has the run logs.
