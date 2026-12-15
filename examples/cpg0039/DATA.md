# cpg0039: where the data for each series is

All paths are on `/project/cell_paint_mono/`. `PROF` = `cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/profiles`,
`BACK` = `cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/backend` (also reachable as
`claude/cpg0039-garcia-fossa-livecellpainting/analyses/from_raw/published_GarciaFossa2025/{profiles,backend}`).

## (i) Original (full): the authors' published profiles

| Use | File | Wells × features | Plates |
|---|---|---|---|
| **Fig 3A–3D** (AgNP; every figure notebook) | `PROF/2021_10_08_AgNPViability/2_FeatSelect_negconNonTrAndAgNP_pycombat.csv` | 180 × 339 | 211008_092824, 211015_065907, 211020_085918 (60 wells each) |
| same, before pyComBat | `PROF/2021_10_08_AgNPViability/2_FeatSelect_negconNonTrAndAgNP.csv` | 180 × 339 | same |
| **Fig 4A–4F** (DILI; every figure notebook, D5 "Original (full)") | `PROF/2022_06_07_DILI/concatenate/2023_2022_DILI_normalized_to_negcon_feature_selected_pycombat.csv` | 261 × 456 | 220607_092050 (47), 220608_152238 (46), 220617_090443 (48), 231006_132517 (60), 231011_183822 (60) |
| D5 side view: Original (full) on the 3 imaged plates | same file, `Metadata_Plate` in {220607_092050_Plate_1, 220608_152238_Plate_1, 220617_090443_Plate_1} | 141 × 456 | the three 2022 plates |
| same, before pyComBat / before feature selection | `.../concatenate/2023_2022_DILI_normalized_to_negcon_feature_selected.csv`, `.../concatenate/2023_2022_DILI_normalized_to_negcon.csv` (1807 features) | 261 | 5 plates |
| Fig 2 (Acidification, category (c)) | `PROF/2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized_negcon.csv` | 30 × 1345 | 220324_134819 (12), 220408_131035 (18) |

Notes on these files:
- AgNP: "negcon" in the file name and in `Metadata_control_type` = Non-treated (12 of 18 wells)
  **plus** the lowest dose of each nanoparticle (Ag40 0.0011 µM, Ag100 0.009 µM); the other 6
  Non-treated wells and 12 of 18 DMSO wells are not marked negcon. This is the
  normalisation reference the authors used for the figure file.
- DILI 2022 plates: the per-plate files (`2022_06_07_DILI_*`, 177 wells) also contain DMSO,
  Tetracycline and Vehicle-ETP wells; the concatenated Fig 4 file keeps 141 of them (the 7 drugs of
  Table 1 + Lactose + Non-treated). Lactose 1 µM has 9 wells, Non-treated 32, every drug × dose 17.
- Channel names: AgNP and DILI files use `CorrGFP` / `CorrPI`; Acidification files use `AOGFP` / `AOPI`;
  our CellProfiler outputs use `AOGFP` / `AOPI` (to map in task B2).
- Other published stages (normalised to all wells, mean aggregation, per-row/per-column pyComBat
  variants, 2023-only files) sit in the same `PROF/<batch>/` folders; no figure notebook reads them
  (some are inputs of the feature-selection version check, `checks/feature_select_version_check.py`).

## (ii) Original (subset): our CellProfiler run on the raw test FOVs

Run `claude/.../analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052`,
physical `cellprofiler_runs/original/cpg0039/Huh7/<plate>/merged/{Image,Cells,Cytoplasm,Nuclei,Nucleoli,Vesicles}.csv`
(per-object, AO green + AO red only; pipeline `cellpaintmono_biological_channels_a60e052`, CellProfiler 4.2.5).

## (iii) MicroSplit (subset): our CellProfiler run on the `mmse` predictions

Run `claude/.../analyses/from_20261124_Huh7_test__microsplit_Huh7/mmse/20261203_cellpaintmono_float32_a60e052`,
physical `cellprofiler_runs/mmse/cpg0039/Huh7/<plate>/merged/*.csv` (same layout).

## Plates, wells and fields in the subsets (both series identical)

| Test set | Plate | Wells | Fields imaged per well (sites) | Fields per well in the full data | FOVs | Cells (orig / mmse) |
|---|---|---|---|---|---|---|
| AgNP | 211008_092824_Plate_1 | 30 (Ag100 × 8 doses × 3 + Non-treated 6) | 4 (1, 6, 11, 16) | 16 | 120 | 2525 / 2571 |
| AgNP | 211015_065907_Plate_1 | 30 | 4 | 16 | 120 | 2237 / 2268 |
| AgNP | 211020_085918_Plate_1 | 30 | 4 | 16 | 120 | 3202 / 3224 |
| DILI | 220607_092050_Plate_1 | 59 (all) | 4 (1, 9, 17, 25) | 25 | 236 | 6077 / 6008 |
| DILI | 220608_152238_Plate_1 | 58 (all) | 4 | 25 | 232 | 7699 / 7613 |
| DILI | 220617_090443_Plate_1 | 60 (all) | 4 | 25 | 240 | 8744 / 8638 |

Fields per well checked in the deposited `load_data.csv` (16 per AgNP well, 25 per DILI well) and in
the split manifest (`claude/cpg0039-garcia-fossa-livecellpainting/split_manifest.csv`, roles
`test_negcon` / `test_perturbation`). The AgNP subset has no Ag40 and no DMSO wells; per Ag100 dose
9 wells, Non-treated 18 wells (as in the full data). The DILI subset has every well of the three
2022 plates, so the 141 Fig 4 wells of those plates are all covered. The 2023 plates
(231006_132517, 231011_183822) have no images and cannot appear in the subsets (D5).

**Excluded FOV** (`claude/cpg0039-garcia-fossa-livecellpainting/data_for_unmixing/Huh7_test/excluded_fovs.csv`):
220607_092050_Plate_1, well C11 (Vehicle-ETP), site 1. It **is present** in both the original and
the mmse `merged/` tables (236 images on that plate), so the reader (B1) must drop it from all series.
The well is not in the Fig 4 table (Vehicle-ETP), so no figure changes.

## Published per-cell data (for the A2 profiling check)

| Plates | File | Content |
|---|---|---|
| AgNP 211008_092824, 211015_065907, 211020_085918 | `BACK/2021_10_08_AgNPViability/<plate>/<plate>.sqlite` (2.2–2.6 GB) | CellProfiler per-object tables (cytominer-database) |
| DILI 220607_092050, 220608_152238, 220617_090443 | `BACK/2022_06_07_DILI/<plate>/<plate>.sqlite` (4.0–4.5 GB) | same; tables Image, Cells, Cytoplasm, Nuclei, Nucleoli, Vesicles, "Object relationships". 220607: 1439 images (load_data lists 1475 = 59 × 25, so 36 images are missing from the backend), 36,252 cells |
| DILI 2023: 231006_132517, 231011_183822 | `PROF/2022_06_07_DILI/<plate>.db` (0.6–0.75 GB) | tables `Per_Image` (1412 / 1453 images), `Per_Cells`, `Per_Cytoplasm`, `Per_Nuclei` (27,462 / 29,096 cells); no Nucleoli/Vesicles tables |
| Acidification AO / LT (4 plates each) | `BACK/2022_03_24_Acidification_{AO,LT}/<plate>/<plate>.sqlite` | same |
| per-well aggregates of each plate | `BACK/<batch>/<plate>/<plate>.csv` | one row per well, `Metadata_Site_Count`, `Metadata_Object_Count`, 1807 features (**mean** per well, from `pycytominer collate`; checked on AgNP 211008 B10: 16446.904 = mean of the 365 cells, the median is 16435). The DILI figure files use the median instead (authors' notebook route), so they cannot be remade from these |
| per-cell CSV exports by the authors | `PROF/2022_06_07_DILI/2022_06_07_DILI_single_cells*.csv`, `PROF/2022_06_07_DILI/2023_newbatch_DILIsingle_cells.csv`, `PROF/2021_10_08_AgNPViability/single_cell/AgNPViability_singlecell.csv`, `PROF/2022_03_24_Acidification_*/..._single_cells.csv` | output of `1_Samples_retrieval.ipynb`, input of `2_AggAnnNormFeat.ipynb` |

Derived data of this reproduction (RF and Morpheus lists, check tables): `downstream_reproduction/cpg0039/original_full/`.
