# Plan: reproducing each paper's downstream analysis (after CellProfiler)

Written 2026-12-11. Status: plan only, no code yet.

## 1. Goal

For each of the four datasets, run the authors' **own** analysis after CellProfiler, step for
step, on three series, and redraw their key figures as a three-way comparison:

| Series | Where its CellProfiler features come from |
|---|---|
| Original (full) | the authors' published files for the whole dataset |
| Original (subset) | our CellProfiler run on the raw test FOVs (`analyses/from_raw/20261203_cellpaintmono_biological_channels_a60e052`) |
| MicroSplit (subset) | our CellProfiler run on the **mmse** predictions of the same FOVs (`analyses/from_<unmixing run>/mmse/`) |

Posterior samples (`sample_0` to `sample_4`) are not used here.

## 2. The authors' repositories (cloned in `/project/cell_paint_mono/`)

| Dataset | Clone | Upstream @ commit | Role |
|---|---|---|---|
| cpg0000 | `2024_Chandrasekaran_NatureMethods/` | jump-cellpainting/2024_Chandrasekaran_NatureMethods @ 56845c7 | profiling configs (`config_files/`, `profiling-recipe/`), mAP and figure notebooks (`benchmark/`) |
| cpg0029 | `2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis/` | broadinstitute/… @ 6ea5d2a | copairs notebooks (`notebooks/`, `utils.py`), per-plate profiles in `copairs_csv/` |
| cpg0036 | `EU-OS_bioactives/` | schmiedc/EU-OS_bioactives @ 3e2c351 | per-site notebooks `Analysis_<SITE>/1–3`, `CellNumber.ipynb`, `Revision/CrossSiteComparison/` |
| cpg0039 | `livecellpainting/` | fefossa/livecellpainting @ f0575bf | figure notebooks `notebooks/Figure3_AgNP/`, `Figure4_DILI/` |
| cpg0039 | `scripts_notebooks_fossa/` (also nested in `livecellpainting/`) | broadinstitute/scripts_notebooks_fossa @ ed1ae52 | profiling (`profiles/cellprofiler/2_AggAnnNormFeat.ipynb`), pyComBat, random forest, plotting helpers |

Several clones contain our own additions or regenerated outputs (see `cellpaintmono-hub/papers/*.md`).
Read pristine files with `git -C <clone> show HEAD:<path>`.

## 3. What each paper does after CellProfiler

All four use **pycytominer** for the middle part (per-well median, then normalise each feature
to the negative-control wells of the same plate with `mad_robustize`, then drop features). What
comes before and after that differs.

### cpg0000 (JUMP pilot, Chandrasekaran 2024)

1. **Per-well profile**: median over all cells of the well (done in the backend step, not in the
   repo config: `aggregate.perform: false`). Files `profiles/<batch>/<plate>/<plate>.csv.gz`.
2. **Annotate** with platemap + `JUMP-Target-1_compound_metadata.tsv`.
3. **Normalise** per plate: `mad_robustize` to the plate's negcon wells, fudge factor 0
   (`*_normalized_negcon.csv.gz`).
4. **Feature selection at batch level** (all plates of the batch together): variance,
   correlation 0.9, drop NA columns, blocklist (`config_compounds_crispr_orf_feature_select.yml`)
   → `*_normalized_feature_select_negcon_batch.csv.gz`. This is what every figure reads.
5. **Fig 4a** (`benchmark/1.0.calculate-map-cp.ipynb`, copairs @ 880f22a): per cell type × time
   × modality, mAP of replicate wells against same-plate negcons (`pos_sameby` = sample,
   `neg_sameby` = plate, `neg_diffby` = negcon flag), 100,000-permutation p values, BH q,
   fraction retrieved at q < 0.05.
6. **Fig 5b** (`benchmark/4.visualize-similarities.ipynb`): consensus profile per compound and
   per gene (median), cosine between compound and the CRISPR/ORF of its target gene.
7. Plotly figures from `2.generate-map-figure.ipynb` and `4.visualize-similarities.ipynb`.

**Exactness check available:** `benchmark/output/for_paper/Figure_4a_source.csv`, `Figure_5b_source.csv`.

### cpg0029 (alternate dyes, Sivagurunathan 2025)

1. Per-well median (cytominer-database `collate.py` + profiling recipe); features of channels
   absent on a plate are dropped per plate.
2. **Normalise** per plate: `mad_robustize` to DMSO.
3. **Feature selection**: variance, correlation, drop NA columns, blocklist (pycytominer defaults).
4. **BR00122249 only** (ChromaLive): drop every feature with "Phase" in the name from
   `*_normalized_negcon`, then rerun feature selection (`Analysis_redo.ipynb`) →
   `*_wo_phasefeatures.csv`.
5. **Fig 4A/4B, phenotypic activity** (`notebooks/PhenotypicActivity.ipynb`, `utils.py`):
   copairs `average_precision` with `pos_sameby` = compound, `neg_diffby` = control type
   (replicates vs DMSO), cosine, batch_size 20,000; `mean_average_precision` with
   null_size 10,000, threshold 0.05, seed 2. Within one plate.
6. **Fig 5A/5B, phenotypic distinctiveness**: same, but `neg_diffby` = compound **and** MoA
   (same-MoA sister compounds are not counted as negatives), DMSO excluded.
7. Marker size in 4B/5B = cell count per well / 100.

**Checked today:** the `copairs_csv/…/BR00122250_normalized_feature_select_negcon_batch.csv` the
figures read is identical to the Gallery profile (676 features, same values). It contains 100
brightfield features, no Actin and no Phase features. The un-normalised profile has 6,546 features.

### cpg0036 (EU-OPENSCREEN bioactives, Wolff 2025)

1. **Per-cell filter** (paper p. e4; code **not** in the repo): drop cells with NaN/inf, then an
   HBOS outlier filter fitted on the whole plate (pyod 1.0.9: 10 bins, alpha 0.1, tol 0.5,
   contamination 0.1).
2. **Per-well median** over up to 9 fields; `Metadata_Object_Count` = cell number. These are the
   Zenodo `*_CP_Profiles_Aggregated.csv` files, where the repo starts (`1_Collect`).
3. **Normalise** per plate (`2_Normalization`): pycytominer 0.2.0 `mad_robustize` to DMSO.
4. **Feature reduction** (`utility_functions.feature_reduction`): variance (0.1/0.1), outlier
   cut-off 100, correlation 0.9; consensus = median over the 4 replicate plates.
5. **Fig 3A/3B** (`CellNumber.ipynb`): histograms of cell number per well, all plates; box plots
   of DMSO / tetrandrine / nocodazole wells. Reads `Metadata_Object_Count` from the `_norm.csv` files.
6. **Fig 3E** (`cross_site_comparison.ipynb`): the four HepG2 sites' normalised profiles combined,
   feature reduction on the combined set (492 features), consensus per compound × plate × site,
   2D UMAP (umap-learn 0.5.3).

**Exactness check available:** earlier work (`microsplit_figure_reproductions/cpg0036_eu_os_bioactives/all_sites_comparison/`)
reproduced the 492 features and the consensus values; UMAP coordinates differ by a rotation
(machine-dependent), fixed by one similarity transform.

### cpg0039 (Live-cell painting, Garcia-Fossa 2025)

1. Per-cell table from the SQLite backend (`1_Samples_retrieval*.ipynb`); cell count = number of
   nuclei per well.
2. **Per-well median**, annotate with platemap (`2_AggAnnNormFeat.ipynb`).
3. **Normalise** per plate: `mad_robustize` to negcon, epsilon 0.
4. **Feature selection**: correlation, variance, drop NA columns, drop outliers (cut-off 500).
5. **pyComBat** batch correction by plate (`pycombat_umap/combat_util.pycombat_generator`, pycombat 0.20).
6. **Fig 3B–3D** (AgNP, `Figure3_AgNP/`): random forest (authors' `random_forest_iterations`,
   100 iterations) and Morpheus t-test marker selection, negcon vs Ag100 0.556 + 1.111 µM;
   top 30 of each, features found by both are plotted as fold change vs negcon (3B); two of
   them per well across doses with t-tests (3C, 3D).
7. **Fig 4E/4F** (DILI): the same selection per drug vs negcon (top 100 each, ~50 shared),
   share of shared features per feature group (4E), split into increased/decreased for
   etoposide and orphenadrine (4F). Orphenadrine 1 µM is dropped (mAP filter).
8. Fig 4A–4C: UMAP (cosine) and HDBSCAN on the pyComBat profiles.

**Exactness check available:** earlier work reproduced the published 4E/4F percentages exactly
from the 5-plate data, and the published 3B fold-change values; the 3B **selection** itself did
not reproduce (19 shared features instead of 8; the authors' Morpheus settings were not recorded).

## 4. Which steps are shared

| Step | cpg0000 | cpg0029 | cpg0036 | cpg0039 | Where it goes |
|---|---|---|---|---|---|
| Read our merged CellProfiler CSVs into one per-cell table with metadata | yes | yes | yes | yes | `cellpaintmono` (general) |
| Per-cell filter | – | – | NaN/inf + HBOS | – | `cellpaintmono`, off by default |
| Per-well median + cell count | yes | yes | yes | yes | `cellpaintmono` |
| Annotate with platemap | yes | yes | yes | yes | `cellpaintmono` |
| `mad_robustize` to negcon, per plate | yes | yes | yes | yes | `cellpaintmono` |
| Feature selection (list of operations from config) | yes (batch level) | yes | yes (own function) | yes | `cellpaintmono` |
| Batch correction | – | – | – | pyComBat | `cellpaintmono`, off by default |
| Match feature sets across series | yes | yes | yes | yes | `cellpaintmono` |
| Metrics (copairs mAP, cosine, percent replicating, RF + Morpheus, UMAP/HDBSCAN) | | | | | `examples/<dataset>/` |
| Figures | | | | | `examples/<dataset>/`, shared style in `cellpaintmono` |

So the general pipeline gets one new step, **profiling** (per-cell table → per-well profiles),
driven by one YAML config per dataset that names each paper's operations and settings. The
metrics and figures stay per dataset in `examples/`.

### Where feature selection happens in each paper

It is always the last profiling step, **after** pycytominer `normalize`, but it lives in a
different place in each paper:

| Paper | Where | Operations | Level |
|---|---|---|---|
| cpg0000 | Broad profiling recipe (`config_compounds_crispr_orf_feature_select.yml`), not a notebook; output `*_normalized_feature_select_negcon_batch.csv.gz` | pycytominer: variance, correlation, missing values, blocklist | whole batch (all plates of a cell line together) |
| cpg0029 | Broad profiling recipe (output `*_normalized_feature_select_negcon_batch.csv.gz`); for BR00122249 again in `utils.phase_removal_and_feature_selection` (called from `Analysis_redo.ipynb`) after dropping "Phase" features | same four | per batch (one plate each) |
| cpg0036 | Notebook: `Analysis_<site>/3_Feature-Selection_Filters*.ipynb` (per site) and `Revision/CrossSiteComparison/cross_site_comparison.ipynb` (all sites together), both calling `utility_functions.feature_reduction` | missing values, variance (0.1/0.1, pycytominer), outliers (100), correlation (0.9) | per site, or all sites combined |
| cpg0039 | Notebook: `scripts_notebooks_fossa/profiles/cellprofiler/2_AggAnnNormFeat.ipynb` | pycytominer: correlation, variance, missing values, outliers (500) | per plate |

All four run inside the pipeline's PROFILING subworkflow (below). The authors' own profiling
notebooks (cpg0036 `2_Normalization`/`3_Feature-Selection_Filters`, cpg0039 `2_AggAnnNormFeat`)
are kept as pristine copies and are what the A2 check compares the pipeline against. The B9
comparison cells sit at the top of each adapted analysis notebook, reading the pipeline's
per-step "dropped features" logs.

### How profiling enters the Nextflow pipeline

**Source of each dataset's settings, in order of preference:** (1) a config file the authors
published, used unchanged; (2) the authors' code (notebook or script), with each setting
copied and its cell cited; (3) the paper's methods text. Every setting is then proven by the A2
check against the authors' published intermediate files.

| Dataset | What the authors published | pycytominer version | Source we use |
|---|---|---|---|
| cpg0000 | Profiling-recipe configs (`config_files/config_compounds.yml`, `config_compounds_crispr_orf_feature_select.yml`, ...) and the recipe itself (submodule @ 3427898) | commit 36241269 (Python 3.7) | (1) the YAMLs, unchanged |
| cpg0029 | No config. Methods text + Gallery file names (`_augmented`, `_normalized_negcon`, `_normalized_feature_select_negcon_batch`) show the same Broad recipe; every intermediate file is on the Gallery; `utils.phase_removal_and_feature_selection` for BR00122249 | not stated (to find out in A2/A4) | (3)+(1)-style recipe YAML written by us, each stage checked against the Gallery files; phase rule from their `utils.py` |
| cpg0036 | No config. `2_Normalization.ipynb`, `3_Feature-Selection_Filters.ipynb`, `utility_functions.feature_reduction`; HBOS step not yet found (A1) | 0.2.0 (+ pyod 1.0.9) | (2) |
| cpg0039 | No config. `scripts_notebooks_fossa/profiles/cellprofiler/2_AggAnnNormFeat.ipynb`, `pycombat_umap/combat_util.py` | 0.2.0 (environment) vs 1.0.1 (requirements): conflict, A2 decides | (2); A2 also decides negcon vs all-well normalisation (both cells exist) |

**Feature selection depends on the pycytominer version.** Up to 0.2.0 (and commit 36241269)
every operation sees all features and the union is dropped; from 1.0.1 on (commit b789165,
Dec 2022) the operations run in order, each on the features still kept, so the result can
differ. This makes the cpg0039 version conflict (0.2.0 vs 1.0.1) matter, and cpg0029's
version has to be pinned from the published files.

**cpg0000 feature selection spans the whole batch:** all 51 plates of 2020_11_04_CPJUMP1
(both cell lines, all modalities and time points) are selected together. For the subsets the
batch is all subset plates of that batch.

**Config format.** The Broad profiling-recipe YAML is the most common published form, so each
dataset's config uses that format (`configs/profiling/<dataset>.yml`): cpg0000's files are used
as they are; the others are written in the same format, with a few added keys for steps the
recipe lacks (`cell_filter: hbos`, `feature_select` arguments such as `outlier_cutoff`,
`freq_cut`, `batch_correct: pycombat`, `drop_features: Phase`).

**Modules (nf-core layout:** `main.nf`, `meta.yml`, `environment.yml`, `tests/main.nf.test`,
`versions.yml` output, `stub:` block, settings through `task.ext.args` / the config file).
One tool step per module, so each step's output is published and checkable:
`PYCYTOMINER_AGGREGATE`, `PYCYTOMINER_ANNOTATE`, `PYCYTOMINER_NORMALIZE`,
`PYCYTOMINER_FEATURESELECT` (also writes the dropped-features log for B9), plus optional
`CELLFILTER_HBOS` (cpg0036) and `PYCOMBAT` (cpg0039), switched on by the config. A
`PROFILING` subworkflow chains them after `MERGE_EXPORTS`, once per series.

**Containers, as for CellProfiler.** The module code is the same for every dataset; the
container differs, because the papers used different pycytominer versions that do not give
identical numbers. A label `pycytominer` with `params.pycytominer_container`, set per dataset
in `examples/<dataset>/profiling.config`. Images: a Biocontainers / Seqera Wave image where the
exact version exists; otherwise a definition file in `containers/` (like
`cellprofiler-4.2.5-runcellpose.def`), needed at least for cpg0000's git commit on Python 3.7.
Datasets that turn out to need the same version share one image.

**Published data path.** For Original (full) the pipeline does not recompute anything: the
notebooks read the published profiles directly (D1). The pipeline runs on the two subset
series, and (A2 check only) on published per-cell data to prove it gives the published profiles.

## 5. Published CellProfiler data for Original (full): what we have

| Dataset | Per-well profiles | Per-cell data | Still to download |
|---|---|---|---|
| cpg0000 | all 51 plates of `2020_11_04_CPJUMP1`, every stage (`2024_Chandrasekaran_NatureMethods/profiles/`) | not local; on the Gallery `workspace/backend/2020_11_04_CPJUMP1/` = 102 files, 987 GiB (22 GiB SQLite per plate) | **one** plate's SQLite (22 GiB), only for the profiling check in task A2 |
| cpg0029 | all plates, every stage (`cpg0029-chroma-pilot/workspace/profiles/`) | local SQLite per plate (≈60 GB each) | nothing |
| cpg0036 | Zenodo 13309566: `Aggregated_Profiles.zip` (all 5 datasets; only FMP unzipped) and the five `2024-08-05_*_norm.csv` | **not deposited anywhere** (Gallery workspace has only `load_data_csv` and metadata) | unzip IMTM/MEDINA/USC; **Zenodo 14776021** (the iScience version: `Profile_Analysis.zip`, `Suplementary_Material.zip`, `QC_Platemaps.zip`, `QC_Correlation_Controls.zip`, `Profile_Analysis_Results.zip` 3.6 GB) |
| cpg0039 | per-batch profiles incl. pyComBat files (`unicamp/workspace/profiles/`) | local SQLite for all 14 plates | nothing |

Download target: `/project/cell_paint_mono/<dataset folder>/…` next to the existing files, then a
link in `claude/<dataset>/analyses/from_raw/published_*/` (the maintainer script regenerates those).

## 6. Gaps and risks found

1. **Feature sets differ between series.** Our runs measure only the unmixed channels.
   cpg0000: 783 of the 5,792 published features involve brightfield, and our merged tables have
   about 3,500 features (1,166 to 1,181 per object). cpg0029 keeps the real brightfield but
   drops Actin (ch8) and 647; cpg0039 names channels `AOGFP`/`AOPI` where the published files
   may use other names; cpg0036 is a pipeline reconstruction, so names may differ. Every
   comparison needs a checked map from our names to theirs.
2. **Fewer fields per well in the subset.** cpg0000 uses 2 of 9 sites, cpg0029 4 of 9,
   cpg0036 4 of 9, cpg0039 4 of 25 (DILI) or 4 of 16 (AgNP). Medians get noisier, and **cell
   counts per well are 2/9 to 4/25 of the full count**. Figures that plot cell number (cpg0036
   3A/3B, cpg0029 4B/5B marker size) need a stated rule.
3. **Fewer wells in the subset.** Normalisation uses fewer negcons (e.g. 12 DMSO wells per
   cpg0029 plate instead of 24), and feature selection and mAP run on far fewer samples. mAP
   depends on how many negatives there are, so Original (subset) is the fair reference for
   MicroSplit (subset); Original (full) is context.
4. **cpg0000 Fig 5b needs compounds and genes of the same target in the subset.** Only the
   `gene_subset` design (all reagents of ATM, GPR119, LPAR1, PNLIP, VEGFA) has them. Fig 4a
   works with both designs.
5. **cpg0036 per-cell HBOS code is not public**, and HBOS is fitted on all cells of a plate.
   On the subset the "plate" is only the test FOVs. Zenodo 14776021 `Profile_Analysis.zip` may
   contain the code: check before writing our own.
6. **cpg0036: which Zenodo version is "published"?** Local norm files are from v1 (13309566,
   dated 2024-08-05). The journal version (14776021) has larger result files. Confirm which
   one the revision notebooks read.
7. **cpg0039 Original (full) for Fig 4 has 5 plates, our subsets only 3** (the 2023 plates
   have no images). A 2022-only pyComBat file exists
   (`2022_06_07_DILI_agg_median_normalized_negcon_feature_select_pycombat.csv`).
8. **cpg0039 profiling notebook is interactive and order-dependent** (file pickers; cells 24 and
   26 both write `df_norm2`, one to negcon, one to all wells). Which one produced each published
   file must be read from the output file names and checked numerically.
9. **cpg0039 Fig 3B selection does not reproduce** from the published profiles (see section 3).
   Use the paper's 8 features as the fixed list, plus our own re-selection per series as a
   second view (as the 2026_10_27 figures already do).
10. **UMAP/HDBSCAN are not stable** across machines or small data changes. Fitting each series
    on its own gives three unrelated pictures.
11. **Package versions differ per paper**: pycytominer commit 3624126 (cpg0000), 0.2.0
    (cpg0036, cpg0039 env), copairs @ 880f22a (cpg0000) and 0.5.1 (cpg0029 notebook output),
    umap-learn 0.5.3, pyod 1.0.9, pycombat 0.20. CellPaintMONO pins pycytominer ≥ 1.0, whose
    defaults differ. Conda envs `eu_os_paper`, `analysis_lcp`, `analysis`, `dye-profiling`
    already exist from the mock-up work.
12. **Two colour schemes exist.** `common/compare_style.py` (charcoal / blue / crimson) and the
    June README (green / vermillion) are out of date. The latest figures (2026_10_27) use
    `2026_10_27/scripts/figure_style.py`.
13. **Excluded FOVs** (cpg0000 BR00116995 I07 s3 and C03 s7; cpg0029 5 FOVs of BR00122246;
    cpg0039 220607 C11 s1) must be left out of all three series' wells consistently.
14. The authors' figure notebooks hard-code their own paths (`/Users/sugan/…`,
    `/home/schmiedc/…`, `C:\Users\Fer\…`). We call their functions, not run their notebooks.

## 7. Decisions

| # | Question | Decision (2026-12-11) |
|---|---|---|
| D1 | What is Original (full)? | **Decided:** exactly the published profiles. A check (notebook only) restricts them to our feature set, to show how much the missing channels alone change. |
| D2 | Feature selection on the subsets | **Superseded for the main notebooks on 2026-12-14 / 2026-12-16** (main notebooks read the subsets on the published feature list, one shared list for both subsets; own selection in `*_own_features` notebooks; see `docs/downstream_deviations.md`). Originally decided: each series runs the paper's own feature selection, unchanged, at the same point in the pipeline as the paper. Then a new **feature-selection comparison** (task B9) checks whether Original (subset) and MicroSplit (subset) kept the same features (expected: nearly the same), and compares both with Original (full). Notebooks get extra cells with the table. |
| D3 | Cell counts with fewer fields | **Decided:** two versions of each cell-count figure: as measured, and scaled to a whole well (× fields per well / fields imaged). |
| D4 | UMAP / HDBSCAN | **Decided:** fit the map on Original (full), place both subsets into it (as in the mock-ups). |
| D5 | cpg0039 Fig 4 | **Decided:** Original (full) = all 5 DILI plates (the authors' published CellProfiler data); the two subsets come from the 3 imaged plates. The write-up states that the raw images of 231006/231011 are missing (the authors confirmed they could not find them). A side check restricts Original (full) to the 3 plates, so a difference can be traced to the 2 extra plates or to the images. Checked: the Gallery has images only for 220607, 220608, 220617; the 2023 plates 231006/231011 exist only as per-cell databases (`profiles/2022_06_07_DILI/*.db`) and profiles. Images could only come from the authors. |
| D6 | Which figures | **Decided:** start from the authors' own analysis notebooks: copy them into CellPaintMONO and turn each into a three-way version, aiming at every figure they make that our subsets can support (inventory, task C0). Notebooks the subsets cannot support are still kept and run on Original (full) only, as a check that we reproduce the published results. The 2026_10_27 set is the minimum. |
| D7 | Outputs | **Decided:** figures and tables live in the notebooks for now. Saving images to `/project/cell_paint_mono` happens only after the user has reviewed and approved them (task D4). Subset profiles (intermediate data the notebooks read) still need a place on `/project`: the reserved `analyses/.../profiles/` slots. |

## 8. Roadmap

Each phase ends in a check. A dataset moves on only when its check passes.

**Who does what.** Phases A and B (downloads, environments, shared code, style, B9) are done in
the main session, because every dataset depends on them. Phase C is then split: one agent per
dataset, working from this plan and the shared code, each in its own `examples/<dataset>/`.
The main session reviews each agent's work against this plan (exact settings, unchanged
analysis code, A2/A3 checks passed, colours) before it is shown to the user.

### Phase A: data and exactness on the published data

- [ ] **A1 Downloads.** cpg0036: unzip IMTM/MEDINA/USC aggregated profiles; download Zenodo
  14776021 into `cpg0036-EU-OS-bioactives/zenodo_14776021/` and list what is in it (HBOS code?
  annotation files `Annotation_Bioactives_HepG2.csv`?). cpg0000: one plate SQLite (e.g. BR00116991).
- [ ] **A2 Profiling check.** Our profiling step applied to the **published per-cell data**
  must give the **published per-well profiles** (to float precision, or explain each difference):
  cpg0000 one plate; cpg0029 BR00122250; cpg0039 the 3 DILI plates and 3 AgNP plates.
  cpg0036 has no per-cell data: check from the aggregated files onward (normalisation,
  reduction), as already done for FMP.
- [ ] **A3 Metric check.** Our metric code on the published profiles must give the published
  numbers: cpg0000 `Figure_4a_source.csv`, `Figure_5b_source.csv`; cpg0029 the
  `*_Result_*_PhenotypicActivity.csv` / `_Distinctiveness.csv` files; cpg0036 492 features and
  the consensus values; cpg0039 4E/4F percentages and 3B fold changes.
- [ ] **A4 Environments.** One locked environment per paper (start from the existing conda envs),
  recorded in each `examples/<dataset>/environment.yml`.

### Phase B: shared code in `cellpaintmono`

- [ ] **B1 Reader** (note: excluded FOVs are still present in some merged files, e.g. cpg0000 BR00116995 C03 s7 / I07 s3 with 0 cells; the ingest step must always get `excluded_fovs.csv`): merged `Image/Cells/Cytoplasm/Nuclei(/Nucleoli/Vesicles).csv` → one per-cell
  table with compartment prefixes and `Metadata_Plate/Well/Site`, excluded FOVs removed.
- [ ] **B2 Feature-name map** per dataset (ours ↔ published), with a test that every mapped
  feature exists on both sides; report which published features we cannot have (e.g. brightfield).
- [ ] **B3 Profiling modules** (see "How profiling enters the Nextflow pipeline"; Python helpers in `cellpaintmono/profiling/`): optional per-cell filter (NaN/inf,
  HBOS), median per well + cell count, annotate, `mad_robustize` per plate to negcon, feature
  selection from a list of operations (plate or batch level), optional pyComBat. Thin wrappers
  around pycytominer so each paper's version can be used.
- [ ] **B4 One recipe-format YAML per dataset** (`configs/profiling/<dataset>.yml`; cpg0000's are the authors' files) with each paper's settings
  (section 3).
- [ ] **B5 Three-way table format**: one long table per figure with a `series` column
  (`original_full`, `original_subset`, `microsplit_predicted_subset`: the keys of figure_style.py), so every figure function takes the same input.
- [ ] **B6 Figure style** (`cellpaintmono/plotting/three_way.py`): port of `figure_style.py`
  (section 10).
- [ ] **B7 Nextflow**: `PROFILING` subworkflow after `MERGE_EXPORTS`, nf-core module layout, one container per pycytominer version (`params.pycytominer_container`), nf-test tests, parameters in `nextflow_schema.json`.
- [ ] **B8** Tests for B1–B5 and B9 on the 10-image test set.
- [ ] **B9 Feature-selection comparison** (`cellpaintmono/profiling/compare_selection.py`).
  Input: the feature list kept by each series. Output, in the notebook:
  1. counts: kept in each series, kept in both subsets, kept only in one, and the same vs
     Original (full) (restricted to features we can measure at all, from B2);
  2. the exact names of every feature that differs, grouped by compartment and channel;
  3. for each differing feature, **which rule removed it** (missing values, low variance,
     outliers, correlation, blocklist, phase rule), found by re-running the paper's operations
     one at a time and recording what each one drops.
  Note: the correlation rule keeps one feature out of each correlated group, so a tiny change in
  the data can swap which one survives; such swaps are reported as pairs.

### Phase C: per-dataset reproduction (`examples/<dataset>/`)

For each dataset: profiles for the two subset series (B3), then the authors' notebooks, copied
and adapted to three series.

- [ ] **C0 Notebook inventory.** For every analysis notebook in the authors' repos: which paper
  figure it makes, which data it reads, and whether our subsets can support it:
  (a) runs on the subsets; (b) runs, but the subset is too small to mean much (e.g. cpg0000
  cross-modality matching on 5 genes); (c) needs data the subsets do not have (e.g. cpg0029
  4 h / 24 h plates, cpg0039 acidification, cpg0036 figures over all 2,464 compounds). Only (a)
  and agreed (b) notebooks are adapted to three series; (c) notebooks are kept and run on
  Original (full) only, as a reproduction check against the paper.
- [ ] **C0b Copy rule.** Pristine copies in `examples/<dataset>/original_notebooks/` (unchanged,
  with source URL, commit and licence), adapted versions next to them. Adaptations: paths,
  loading three series, the series colours and Nature Methods format; the analysis code stays
  the authors'. Licences: cpg0000 BSD-3/CC0, cpg0029 BSD-3, cpg0036 MIT, scripts_notebooks_fossa
  MIT. `fefossa/livecellpainting` has no licence file; the user has the authors' permission to
  copy it and is telling them where the copies go. SOURCE.md records this.
- [ ] **C1 cpg0029** first (all data local, single plate per dye set, copairs settings fully
  known). Profiles for 5 plates × 2 series; BR00122249 phase rule; activity and distinctiveness
  mAP; Fig 4A/4B, 5A/5B.
- [ ] **C2 cpg0000.** Batch-level feature selection across all 51 plates of 2020_11_04_CPJUMP1 (all published plates share the same 904 features); Fig 4a
  for both designs, Fig 5b for `gene_subset`; fraction retrieved as a table.
- [ ] **C3 cpg0039.** Profiles + pyComBat for AgNP and DILI; Fig 3B (paper's 8 features and
  re-selected), 3C/3D with t-tests, 4E/4F; optional 4A–4C.
- [ ] **C4 cpg0036.** HBOS filter (code from A1 if found), per-well median, normalisation,
  reduction; Fig 3A/3B for all five panels (B1001 × R1–R4 at each site); Fig 3E projection.

### Findings from Phase A so far (2026-12-13)

- **Randomness in the authors' code** (cpg0000 copairs null without a seed; cpg0036
  `utility_functions` uses Python `random` without a seed; cpg0029 p values): the three-way
  notebooks set one fixed seed before each random step, the same for all three series, and
  report the spread over 10 seeds next to each affected number.
- **cpg0036 HBOS per-cell filter: code not published** (absent from git and both Zenodo
  records; only Methods p. e4). Our implementation follows the Methods text (source level 3)
  and is marked as such; no per-cell data exists to check it against.
- **cpg0029 recipe configs found** in broadinstitute/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad
  (not cited in the paper): pycytominer @ 36241269, recipe @ 51a3a4b, `image_features: true`.
  With them our profiling step remakes the published `_normalized_feature_select_negcon_batch`
  of all 5 plates exactly (676 / 703 / 590 / 617 features, difference 0). The "1.x before 1.7"
  found earlier applies only to the BR00122249 phase rule, which the authors ran in a notebook.
- **Published per-well profiles are means** (cpg0000, cpg0029): they come from pycytominer
  `collate`, which hardcodes the mean (see `configs/profiling/README.md`). Configs set
  `aggregate.method: mean`. cpg0000 BR00116991 then matches the published backend CSV in every
  value except 39 correlation features (`Correlation_K_*`, `Correlation_Overlap_*` with Mito):
  6,030 of 2.2 million values, up to 5.7 % apart. Cause: some cells store these values as
  text, not numbers, in the published SQLite. Our step leaves those cells out of the mean; the
  published file counts them as 0. Example, well A02 Cells_Correlation_K_AGP_Mito: 3 of 1,438
  cells are text; mean of the other 1,435 = 0.556066 (ours), and 0.556066 x 1435 / 1438 =
  0.554906 = the published 0.5549060. The text is the word 'nan' (blank measurements; 626 cells of
  this feature on BR00116991). Decided 2026-12-13: copied (`aggregate.blank_as_zero` in
  cpg0000.yml); on our BR00117024 it changes 102 well values in 27 of 3,513 features.
- **cpg0000 aggregation** was published without image features or object counts, although the
  authors' config lists image features (their own code stops on that setting).
- UMAP layouts differ between machines in cpg0000 and cpg0036 (unpinned numba / pynndescent);
  three-way UMAPs are compared within one run, never against the published coordinates.
- **cpg0039 AgNP (Fig 3) route proven** (2026-12-13): the published
  `2_FeatSelect_negconNonTrAndAgNP.csv` = backend per-well **means** + the figure file's labels
  (12 negcon per plate: Non-treated and the lowest dose of each particle; the deposited platemaps
  mark 6) + per-plate `mad_robustize` to negcon (epsilon 0) + feature selection (correlation,
  variance, NA columns, outliers 500). 338 of 339 features identical, values to 5e-13; the one
  difference is a tie between two identical columns. Platemaps with the figure labels:
  `examples/cpg0039/profiling/platemaps_agnp_figure/`. In the subsets, plate 211008 has only 3
  control wells among its 30 subset wells (9 on the other two plates).
- **cpg0039 DILI (Fig 4) route proven**: per-cell **median** per well, platemap, per-plate
  `mad_robustize` to negcon remakes the published plate 220607 exactly (1,807 features, 59
  wells, largest difference 1e-10); the backend mean files do not. Feature selection +
  pyComBat by plate (the authors' `combat_util.pycombat_generator`) on the published joined
  table remakes the published `_feature_selected_pycombat.csv` (456 of 456 features, values to
  4e-8). Subsets: in Original (subset), 11 vesicle-shape (Zernike) features are blank in 2 etoposide
  wells of 220607 (B9, B10). The wells do have vesicles (5,864 and 6,373); a cell's mean vesicle
  Zernike is blank if any of its vesicles has no Zernike value, and in B9/B10 no cell had a
  complete set (corrected 2026-12-16; earlier text said "no vesicles"). pyComBat refuses blanks, so
  features blank in any well are left out before it (listed per series in `*_blank_features.csv`).
- **cpg0036 cell filter**: the HBOS filter (Methods) is fitted on the 2,977 features of the
  published per-well files; our CellProfiler tables have 35 more (positions, object numbers,
  parent/child links), left out first. Plate FMP HepG2 B1001 R1 (original subset): 23,890 cells,
  17 with blank or infinite values, 2,388 outliers (10%), 21,485 kept.

### Phase D: write-up and integration

- [ ] **D1** One summary table across datasets: for each figure, the number the paper's
  conclusion rests on (e.g. fraction retrieved, median mAP, share of matching features) in all
  three series, with the Original (subset) vs MicroSplit (subset) difference.
- [ ] **D2** Update `examples/README.md`, the main README pipeline section, and the pipeline
  schematic `assets/metro_map.mmd` + `docs/images/metro_map.svg` (new step 6, profiling and
  figure reproduction).
- [ ] **D3** Update `claude/` metadata and catalog through the maintainer script (the `claude/`
  tree is read-only for agents; ask the owner).
- [ ] **D4** After the user has run the notebooks and approved the figures: save them as images
  to `/project/cell_paint_mono` (place to be agreed then).

## 9. Proposed layout in `examples/`

```
examples/
  cpg0000_jump_pilot/
    README.md                         what the paper does, what we change, notebook -> figure table
    environment.yml                   locked to the paper's versions
    feature_map.csv                   our names <-> published names
    original_notebooks/               the authors' notebooks, unchanged (+ SOURCE.md: URL, commit, licence)
    00_check_on_published_data.ipynb  tasks A2/A3: our code reproduces the paper's numbers
    01_profiles_three_series.ipynb    subset profiles (config: configs/profiling/cpg0000.yaml)
    1.0.calculate-map-cp_3way.ipynb   adapted copies, named after the authors' notebooks
    2.generate-map-figure_3way.ipynb
    4.visualize-similarities_3way.ipynb
    ...
  cpg0029_chroma_pilot/               same structure
  cpg0036_eu_os_bioactives/           same structure
  cpg0039_livecellpainting/           same structure
```

Figures are shown inline in the notebooks; nothing is written to `/project` until approved (D4).

## 10. Figure style (from the latest iteration, 2026_10_27)

| Series | Colour | Fill |
|---|---|---|
| Original (full) | green `rgb(0,158,115)` | `rgb(166,221,206)` |
| Original (subset) | orange `rgb(230,159,0)` | same colour, alpha ≈ 0.45 |
| MicroSplit (subset) | blue `rgb(0,114,178)` | same colour, alpha ≈ 0.45 |

Wong colour-blind-safe palette. Plotly. Every text 7 pt Arial (Liberation Sans on this host),
panel letters 8 pt bold lower case; axis lines 0.5 pt, data lines 0.75 pt; no grid; white
background; 300 dpi PNG; widths 89 / 120 / 180 mm, height ≤ 225 mm; series order full → subset
→ MicroSplit; legend below the plot. Where the paper colours by something else (cpg0029 dye
set, cpg0039 plate), keep the paper's colours for that and use the series colours for outlines
or grouping, as the 2026_10_27 figures do. Source: `microsplit_figure_reproductions/2026_10_27/scripts/figure_style.py`.
