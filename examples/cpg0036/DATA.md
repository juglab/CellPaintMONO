# cpg0036: where the data are

All paths are physical paths. The read-only view `/project/cell_paint_mono/claude/cpg0036-EU-OS-bioactives/`
links to the same places.

## (i) Original (full): the authors' published files

Two Zenodo records. The aggregated profiles zip is **byte-identical** in both (md5
`2bfcec01b0801c777df395eb808a6940`), and the five `_norm.csv` files of 13309566 are identical to the
ones in 14776021 (`cmp`). So v1 and the iScience version give the same profiles; 14776021 adds the
rest of the authors' project folder.

| What | Path | Notes |
|---|---|---|
| Per-well profiles, per plate (start of the authors' code) | `/project/cell_paint_mono/cpg0036-EU-OS-bioactives/zenodo_13309566/aggregated_data/<FMP_U2OS,FMP_HepG2,IMTM_HepG2,MEDINA_HepG2,USC_HepG2>/*_CP_Profiles_Aggregated.csv` | 28 plates per dataset (7 plates B1001–B1007 x R1–R4). Median over the cells of a well after the HBOS filter; `Metadata_Object_Count` = cells per well. FMP was unzipped before; IMTM/MEDINA/USC unzipped 2026-12-13. Second copy: `zenodo_14776021/Aggregated_Profiles/aggregated_data/` |
| The authors' whole `results/` folder (Aug 2024) | `/project/cell_paint_mono/cpg0036-EU-OS-bioactives/zenodo_14776021/Profile_Analysis_Results/results/` | `*_raw.csv`, `*_norm.csv`, `*_norm_median_full.csv`, `*_Features.csv`, `*_low-active.csv`, `*_non-replicating.csv`, `*_toxic_all.csv`, `*_norm_reduced_filtered(_median).csv`, `ProfileViz/` … all dated 2024-08-05. Also a stray partial file `.2024-08-05_FMP_HepG2_norm.csv.3UPf8k` (hidden, not matched by the notebooks' patterns). |
| The authors' `revision_results/` (Nov 2024 – Jan 2025) | `…/zenodo_14776021/Profile_Analysis_Results/revision_results/` | UMAP coordinates, combined-cell-line feature selection, toxic lists of IMTM/MEDINA/USC, pairing compounds |
| Annotations the notebooks read | `…/zenodo_14776021/Profile_Analysis_Results/annotations/` | `2022-07-08_Annotation_Bioactives_HepG2.csv`, `2023-05-23_Annotation_Bioactives_U2OS_Corrected.csv`, `2023-08-14_Annotation2_IMTM_HepG2.csv`, `2023-11-28_Annotation_<MEDINA,USC>_HepG2.csv`, P&D exports, `2024-08-02_EOS_pdid.csv`, `2024-08-02_Tubulin.csv`, Broad MeSH labels |
| Same five `_norm.csv` (v1 download) | `/project/cell_paint_mono/cpg0036-EU-OS-bioactives/zenodo_13309566/profile_analysis_results/2024-08-05_*_norm.csv` | identical to the ones above |
| The authors' figures, supplement, QC PDFs, code snapshot | `…/zenodo_14776021/{Profile_Analysis_Figures,Suplementary_Material,QC_Platemaps,QC_Correlation_Controls,Profile_Analysis}/` | `Suplementary_Material/Suppl_FeatureReduction_*.txt` = published feature counts per step |
| Downloaded zips (md5 checked against the Zenodo API) | `…/zenodo_14776021/_zips/` | 7 zips, 5.5 GB |

**Not deposited anywhere:** per-cell data (no SQLite / per-cell CSV; the Gallery workspace has only
`load_data_csv` and metadata), the HBOS filter / aggregation code, `2022-05-13_MOA_Broad.csv`,
`compound_analysis/*_nocodazole_cluster.csv`, and the inputs of `Annot_file.ipynb`.
So the A2 profiling check for cpg0036 can only start from the aggregated per-well files.

Rows in the published `_norm.csv`: FMP U2OS 10,629; FMP HepG2 10,697; IMTM 10,668; MEDINA 10,735; USC 10,747 wells
(of 28 x 384 = 10,752), 2,984 columns.

## (ii) Original (subset): our CellProfiler run on the raw test FOVs

`/project/cell_paint_mono/cellprofiler_runs/original/cpg0036/<HepG2|U2OS>/<SITE>_<line>_B1001_R<n>/merged/{Image,Cells,Cytoplasm,Nuclei}.csv`
(claude view: `analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052/run/`). Pipeline: our
reconstruction of the paper's CellProfiler 4.1.3 pipeline (`cellprofiler_pipelines/biological_channels/cpg0036/`).
Per-well profiles slot (empty, for Phase B): `analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052/profiles/`.

## (iii) MicroSplit (subset), variant `mmse`

`/project/cell_paint_mono/cellprofiler_runs/mmse/cpg0036/<HepG2|U2OS>/<SITE>_<line>_B1001_R<n>/merged/…csv`
(claude view: `analyses/from_20261124_allsites_<line>_test__microsplit_allsites_<line>/mmse/20261203_cellpaintmono_float32_a60e052/plates/`).
Profiles slot (empty): `…/mmse/20261203_cellpaintmono_float32_a60e052/profiles/`.

## Coverage of the subsets (both series identical: same FOVs)

Plate B1001 x R1–R4 at each dataset; fields **2, 4, 6, 8 of the 9** imaged per well (full data: up to 9).
Test FOV list: `claude/cpg0036-EU-OS-bioactives/data_for_unmixing/allsites_<line>_test/test_fovs.csv`.
No excluded FOVs for cpg0036 (`excluded_fovs.csv`: none). Every test FOV has a row in `Image.csv` in both series.

| Plate | FOVs | Wells | compound wells | DMSO | Noco | Tetr | cells, Original (subset) | cells, MicroSplit mmse |
|---|---|---|---|---|---|---|---|---|
| FMP_HepG2_B1001_R1 | 224 | 56 | 40 | 12 | 2 | 2 | 23,892 | 24,086 |
| FMP_HepG2_B1001_R2 | 220 | 55 | 39 | 12 | 2 | 2 | 14,686 | 15,876 |
| FMP_HepG2_B1001_R3 | 224 | 56 | 40 | 12 | 2 | 2 | 23,239 | 22,493 |
| FMP_HepG2_B1001_R4 | 220 | 55 | 39 | 12 | 2 | 2 | 23,551 | 24,463 |
| IMTM_HepG2_B1001_R1 | 216 | 54 | 38 | 12 | 2 | 2 | 25,225 | 26,133 |
| IMTM_HepG2_B1001_R2 | 224 | 56 | 40 | 12 | 2 | 2 | 36,764 | 38,897 |
| IMTM_HepG2_B1001_R3 | 220 | 55 | 39 | 12 | 2 | 2 | 31,750 | 32,670 |
| IMTM_HepG2_B1001_R4 | 223 | 56 | 40 | 12 | 2 | 2 | 27,532 | 28,449 |
| MEDINA_HepG2_B1001_R1 | 224 | 56 | 40 | 12 | 2 | 2 | 53,519 | 57,820 |
| MEDINA_HepG2_B1001_R2 | 224 | 56 | 40 | 12 | 2 | 2 | 56,103 | 61,095 |
| MEDINA_HepG2_B1001_R3 | 224 | 56 | 40 | 12 | 2 | 2 | 32,304 | 30,839 |
| MEDINA_HepG2_B1001_R4 | 224 | 56 | 40 | 12 | 2 | 2 | 30,874 | 30,251 |
| USC_HepG2_B1001_R1 | 224 | 56 | 40 | 12 | 2 | 2 | 37,478 | 37,130 |
| USC_HepG2_B1001_R2 | 224 | 56 | 40 | 12 | 2 | 2 | 37,511 | 37,068 |
| USC_HepG2_B1001_R3 | 224 | 56 | 40 | 12 | 2 | 2 | 42,515 | 44,356 |
| USC_HepG2_B1001_R4 | 224 | 56 | 40 | 12 | 2 | 2 | 20,994 | 21,519 |
| FMP_U2OS_B1001_R1 | 200 | 50 | 38 | 12 | **0** | **0** | 14,717 | 14,443 |
| FMP_U2OS_B1001_R2 | 216 | 54 | 38 | 12 | 2 | 2 | 15,406 | 15,275 |
| FMP_U2OS_B1001_R3 | 216 | 54 | 38 | 12 | 2 | 2 | 15,408 | 15,321 |
| FMP_U2OS_B1001_R4 | 220 | 55 | 39 | 12 | 2 | 2 | 17,820 | 17,500 |

Cells = sum of `Count_Cells` in `Image.csv` (before any per-cell filter). Totals: HepG2 3,563 FOVs, U2OS 852 FOVs.
Wells with fewer than 4 FOVs: IMTM R4 P08 (field 2 is not in the deposition). Some wells of the
design (40 compounds) are missing on some plates (38–39 compound wells), and FMP U2OS B1001_R1 has no
positive-control wells in the test set.

**Cell counts:** a subset well has 4 of 9 fields, so `Metadata_Object_Count` from the subset is about
4/9 of the published one (decision D3: show as measured and scaled x 9/4).
