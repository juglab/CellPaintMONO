# cpg0029: data map

All paths are on `/project/cell_paint_mono`. `claude/` paths are the read-only catalogue view
(`claude/catalog.csv`); the physical location is given where it differs. Everything listed
here is read-only for this work; our own outputs go to
`/project/cell_paint_mono/downstream_reproduction/cpg0029/`.

Design shared by the five plates (platemap `S-C-7314-04-CMP-001`): 384 wells = 90 compounds
× 4 wells + 24 DMSO wells, 9 sites (fields) per well, 48 h.

| Dye set (split group) | Plate | Batch |
|---|---|---|
| Standard CP (`standard_cp`) | BR00122250 | 2023_05_15_Batch1 |
| CP + MitoBrilliant (`mitobrilliant`) | BR00122246 | 2023_05_15_Batch1 |
| CP + Phenovue phalloidin 400LS (`phalloidin_400ls`) | BR00122247 | 2023_05_17_Batch2 |
| Standard CP exposed to ChromaLive (`post_chromalive_cp`) | BR00122248 | 2023_05_17_Batch3 |
| ChromaLive + Hoechst (`chromalive`) | BR00122249 | 2023_08_02_Batch5 |

## (i) Original (full): published profiles

Gallery workspace `cpg0029-chroma-pilot/workspace/profiles/<batch>/<plate>/`
(catalogue: `claude/cpg0029-chroma-pilot/analyses/from_raw/published_Sivagurunathan2025/profiles`).
Stages per plate: `<plate>.csv.gz` (per-well median), `_augmented`, `_normalized`,
`_normalized_negcon` (mad_robustize to DMSO), `_normalized_feature_select_batch`,
`_normalized_feature_select_negcon_batch` (what the figures read); Batch1 also `_withActin`, `_woActin`.

| Plate | Feature-selected file the figures read | Wells | Features | Fields per well |
|---|---|---|---|---|
| BR00122250 | `profiles/2023_05_15_Batch1/BR00122250/BR00122250_normalized_feature_select_negcon_batch.csv.gz` | 384 | 676 | 9 |
| BR00122246 | `profiles/2023_05_15_Batch1/BR00122246/BR00122246_normalized_feature_select_negcon_batch.csv.gz` | 383 (P01 missing: corrupt images) | 676 | 9 |
| BR00122247 | `profiles/2023_05_17_Batch2/BR00122247/BR00122247_normalized_feature_select_negcon_batch.csv.gz` | 384 | 703 | 9 |
| BR00122248 | `profiles/2023_05_17_Batch3/BR00122248/BR00122248_normalized_feature_select_negcon_batch.csv.gz` | 384 | 590 | 9 |
| BR00122249 | **not on the Gallery**: `2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis/copairs_csv/UpdatedCopairsVersion/BR00122249_normalized_feature_select_negcon_batch_wo_phasefeatures.csv` (phase rule applied; made by `Analysis_redo.ipynb`) | 384 | see REPRODUCTION_CHECK.md | 9 |

Feature counts = non-`Metadata_` columns of the Gallery files (17 metadata columns).

The authors' repository copies in `copairs_csv/UpdatedCopairsVersion/<plate>_normalized_feature_select_negcon_batch.csv`
and `<plate>_normalized_negcon.csv` are **byte-identical** to the Gallery `.csv.gz` files
(md5 checked for all five plates; they are gzip files despite the `.csv` name).

Other published files the notebooks read:
- `copairs_csv/LC00009948_MoA_Common_Names.csv` (compound → MoA, common name).
- `copairs_csv/UpdatedCopairsVersion/BR00122249_normalized_negcon_wo_phasefeatures.csv` (phase columns dropped, not feature-selected; input of the 48 h arm of Fig 6/7).
- Published result CSVs (the A3 reference): `copairs_csv/UpdatedCopairsVersion/*_Result_NegconNorm_mAP_{PhenotypicActivity,Distinctiveness,Distinctiveness_not_excluding_siscpds,wrt_Control_woNAN,wrt_Treatment_woNAN}.csv`
  and `*_Aggregate_result_...`; repo root `fraction_retreived.csv`, `fraction_retrieved_trmt.csv`, `Supplemental_Table_2.csv`.
- Early time points (Fig 6/7, category c, not in our subsets): Gallery
  `profiles/2023_08_15_Batch6/BR00122248{,_24h}/` (4 h is the folder without suffix) and
  `profiles/2024_02_02_Batch8/BR00122249_{4h,24h}/`; byte-identical copies of their
  `_normalized_negcon` in `copairs_csv/UpdatedCopairsVersion/EarlyTimePointProfiles/`, which also
  holds the authors' phase-free / feature-selected versions and result CSVs.

## (ii) Original (subset): our CellProfiler on the raw test FOVs

`claude/cpg0029-chroma-pilot/analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052/run/<group>/<plate>/merged/`
(physical: `cellprofiler_runs/original/cpg0029/<group>/<plate>/merged/`), files
`Image.csv`, `Cells.csv`, `Cytoplasm.csv`, `Nuclei.csv`, `Experiment.csv`, `merge_report.json`.
CellProfiler 4.2.4, deposited pipelines restricted to the unmixed channels + real brightfield.
Profiles slot (empty, for Phase B/C): `.../20261203_cellpaintmono_biological_channels_a60e052/profiles/`.

## (iii) MicroSplit (subset): our CellProfiler on the `mmse` predictions

`claude/cpg0029-chroma-pilot/analyses/from_20261124_<group>_test__microsplit_<group>/mmse/20261203_cellpaintmono_float32_a60e052/plates/<plate>/merged/`
(physical: `cellprofiler_runs/mmse/cpg0029/<group>/<plate>/merged/`), same files.
Profiles slot (empty): `.../mmse/20261203_cellpaintmono_float32_a60e052/profiles/`.

## Coverage of the subsets (counted from `merged/Image.csv`)

| Plate | Group | FOVs (ii) | FOVs (iii) | Wells | Fields per well (subset / full) |
|---|---|---|---|---|---|
| BR00122250 | standard_cp | 528 | 528 | 132 | 4 / 9 |
| BR00122246 | mitobrilliant | 523 | 523 | 131 | 4 / 9 (O01: 3) |
| BR00122247 | phalloidin_400ls | 528 | 528 | 132 | 4 / 9 |
| BR00122248 | post_chromalive_cp | 528 | 528 | 132 | 4 / 9 |
| BR00122249 | chromalive | 528 | 528 | 132 | 4 / 9 |

132 wells = 30 compounds × 4 wells + 12 DMSO wells (seed 42; `claude/cpg0029-chroma-pilot/split_manifest.csv`).
Excluded FOVs (`claude/cpg0029-chroma-pilot/data_for_unmixing/mitobrilliant_test/excluded_fovs.csv`):
BR00122246 O01 s1 and P01 s1/s3/s8/s9 (raw images all zero). They are absent from both
subset series, so P01 drops out entirely (131 wells) — the same well the published
BR00122246 profile lacks — and O01 (DMSO) has 3 fields.
Consequences for the figures: per-well cell counts in the subsets are about 4/9 of the full
count (Fig 4B/5B marker size; plan decision D3); normalisation uses 12 DMSO wells instead of 24.

## Published per-cell data (for the A2 profiling check)

Gallery backend `cpg0029-chroma-pilot/workspace/backend/<batch>/<plate>/<plate>.sqlite`
(catalogue: `.../published_Sivagurunathan2025/backend`), one SQLite per plate, plus
`<plate>.csv` (the per-well aggregate written by the recipe) and, for Batch1,
`<plate>_withActin.csv`:

| Plate | SQLite size |
|---|---|
| BR00122250 | 58.6 GB |
| BR00122246 | 60.3 GB |
| BR00122247 | 60.5 GB |
| BR00122248 | 56.0 GB |
| BR00122249 | 50.8 GB |
| BR00122248 (4 h), BR00122248_24h, BR00122249_4h, BR00122249_24h | 4.0, 7.0, 3.9, 6.1 GB |

CellProfiler per-image outputs of the authors: `cpg0029-chroma-pilot/workspace/analysis/<batch>/`.
