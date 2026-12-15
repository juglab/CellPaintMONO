# cpg0000 (JUMP pilot, CPJUMP1): inventory of the authors' analysis code

Source: `jump-cellpainting/2024_Chandrasekaran_NatureMethods` @ 56845c7, clone at
`/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods`. The paper's code-availability
statement cites commit 6ba3fcd; between 6ba3fcd and 56845c7 only `benchmark/7.create-tables.ipynb`
and the outputs of `3.generate-umap-figure.ipynb` (rasterised figures, re-run Extended Data 5–10
source table) changed. Pristine copies: `original_notebooks/` (see `SOURCE.md`).

## What our subsets contain (per cell line, from `split_manifest.csv`, test FOVs only)

All 20 primary plates of the cell line, sites 3 and 7 of 9, 8 fixed negcon well positions per plate.

| Design | Compounds | CRISPR guides | ORFs | Genes shared across modalities |
|---|---|---|---|---|
| `gene_subset` | 11 | 10 | 5 | 5 (ATM, GPR119, LPAR1, PNLIP, VEGFA): every reagent of each |
| `random_wells` | 13 | 12 | 6 | chosen at random, so cross-modality pairs are rare |

The full data have 303 compounds, 302 CRISPR guides and 160 ORFs per cell line.

## Categories

- **(a)** runs on our subsets and the result means something.
- **(b)** runs, but the subset is too small for the result to mean much.
- **(c)** needs data the subsets do not have.
- **(m)** uses only metadata (plate maps, compound annotations). The result is the same in every series, so it is run once, as a check.
- **(x)** not part of the published paper (superseded or another feature set). Copied, not run.

## Analysis notebooks (`benchmark/`, `visualization/`)

| Notebook | Paper figure / table | Reads | Writes | Category |
|---|---|---|---|---|
| `benchmark/0.create-experiment-metadata.ipynb` | none (plate metadata used by all others) | `metadata/platemaps/*/barcode_platemap.csv`, `benchmark/input/2020*.csv` | `output/experiment-metadata.tsv` | (a), a helper |
| `benchmark/1.0.calculate-map-cp.ipynb` | Fig. 4a (replicate retrieval), 4b (sister compound / sister guide matching), 4c (compound–gene matching); Supp. Table 2 numbers | `*_normalized_feature_select_negcon_batch.csv.gz` of the 40 primary plates (density 100 %, no antibiotics, no Cas9 compound plates), `input/JUMP-Target-1_compound_metadata_additional_annotations.tsv`, `output/experiment-metadata.tsv` | `output/cellprofiler_{replicability,matching,gene_compound_matching}_{map,fr}.csv` | 4a: (a), both designs. 4b, 4c: (b) for `gene_subset` (5 genes, a handful of pairs), (c) for `random_wells` (almost no sister or compound–gene pairs) |
| `benchmark/1.1.calculate-map-cp-orf-same.ipynb` | Extended Data Fig. 1 (ORF replicates in the same well position) | ORF plates' `*_normalized_feature_select_negcon_batch` | `output/cellprofiler_replicability_orf_same_{map,fr}.csv` | (b): 5–6 ORFs per design |
| `benchmark/1.2.calculate-map-cp-orf-different.ipynb` | Extended Data Fig. 1 (ORF replicates in different positions) | same | `output/cellprofiler_replicability_orf_different_{map,fr}.csv` | (b) |
| `benchmark/1.3.rename-output-columns.ipynb` | none (renames `q_value` → `corrected_p_value` etc. in the mAP tables) | the five `*_map.csv` | the same files, in place | (a), a helper |
| `benchmark/2.generate-map-figure.ipynb` | Fig. 4a, 4b, 4c, Extended Data Fig. 1 (plotly) | the mAP tables | `output/for_paper/Figure_4{a,b,c}_source.csv`, `Extended_data_figure_1_source.csv` | 4a: (a); 4b, 4c, ED1: (b) |
| `benchmark/3.generate-umap-figure.ipynb` | Extended Data Figs. 5–10 (UMAPs by cell type/time, Cas9, density, repeat imaging, time delay, antibiotics) | `*_normalized_feature_select_negcon_batch` of **all** batches incl. the secondary plates | `output/for_paper/Extended_data_figures_5-10_data_source.csv` | (c): the secondary plates (densities, Cas9, antibiotics, re-imaging, time delay) are not in our subsets |
| `benchmark/4.visualize-similarities.ipynb` | Fig. 5a (ORF vs CRISPR of the same gene), Fig. 5b (compound vs CRISPR/ORF of its target); Supp. Tables 3, 4 (Fisher tests) | primary plates' `*_normalized_feature_select_negcon_batch`, compound annotations | `output/compound_genetic_perturbation_cosine_similarity.csv`, `output/for_paper/Figure_5{a,b}_source.csv`, `output/cosine_similarities*_threshold_pvalue.csv` | (b) for `gene_subset` (5 genes); (c) for `random_wells` |
| `benchmark/5.analyze-polypharmacology.ipynb` | supplementary figures on targets per compound and compounds per target class | compound and CRISPR annotations only | figures only | (m) |
| `benchmark/6.perform-t-tests.ipynb` | Supp. Table 2 p values (mAP vs baseline; CRISPR vs ORF) | the mAP tables | `output/{replicability,matching,gene_compound_matching,crispr_orf}_pvalue.csv` | replicability: (a); the rest (b) |
| `benchmark/7.create-tables.ipynb` | Supp. Tables 2–6 (markdown) | p-value tables, fraction retrieved, cosine list | printed tables only | as 6 |
| `benchmark/8.create-main-umap.ipynb` | Fig. 2 (UMAP of the A549 primary plates) | A549 primary plates' profiles, cosine list | `output/for_paper/Figure_2_source.csv` | (b): ~30 perturbations per design instead of 765; UMAP must be fitted on Original (full) and the subsets placed into it (plan D4) |
| `benchmark/9.count-datapoints.ipynb` | Supp. Table 2 (n per box) | the mAP tables | printed only | (a) |
| `benchmark/10.analyze-brd4.ipynb` | Extended Data Fig. 2 text (BRD4 / PLK1 matches) | mAP tables, cosine list, compound annotations | printed only | (c): no BRD4 or PLK1 reagent is in our subsets |
| `benchmark/11.analyze-compounds-targeting-brd4.ipynb` | Extended Data Fig. 2 support (cosine of BRD4 compounds) | primary plates' profiles | figure only | (c) |
| `benchmark/12.visualize-brd4.ipynb` | Extended Data Fig. 2 (image montage) | downloads raw images from S3 | images only | (c); image montage, not a profile analysis: copied, not adapted, not run |
| `visualization/0.visualize_platemap.ipynb` | Extended Data Fig. 4a–c (plate maps) | plate maps, external metadata | figures only | (m) |
| `visualization/1.visualize_clinical_phase.ipynb` | Extended Data Fig. 4d (clinical phase) | `visualization/input/repurposing_drugs_20180907.txt` | figure only | (m) |
| `benchmark/utils.py` | helper (`load_data`, `consensus`, `run_pipeline` with copairs, `PrecisionScores`) | | | imported by the above |
| `benchmark/old_notebooks_v1/*.ipynb` (19 files + `utils.py`) | earlier version (NeurIPS 2021 preprint: percent replicating, older AP code) | | | (x) |
| `benchmark/old_notebooks_v2/2.calculate-map-dp.ipynb` | mAP on DeepProfiler features (not in the Nature Methods paper) | `2020_11_04_CPJUMP1_DL` spherized profiles | | (x) |

## Profiling code (the A2 reference)

No notebook: the per-well profiles were made by the Broad profiling recipe.

| File | Role |
|---|---|
| `profiling-recipe/profiles/profiling_pipeline.py`, `profile.py`, `utils.py` (submodule @ 3427898) | runs aggregate → annotate → normalize → feature_select from a YAML config |
| `config_files/config_compounds.yml`, `config_crispr.yml`, `config_orf.yml` | per-plate steps: annotate (platemap + external metadata), normalize (`mad_robustize`, to all wells and to negcon), aggregation **off** (`aggregate.perform: false`; the per-well median came from the backend step) |
| `config_files/config_compounds_crispr_orf_feature_select.yml` | batch-level feature selection over all plates of the batch → `*_normalized_feature_select_negcon_batch.csv.gz` (what every figure reads) |
| `config_files/config_{compounds,crispr,orf}_dl.yml`, `config_timepoint.yml`, `config_bleaching.yml` | DeepProfiler and secondary batches; not needed for the figures |
| `profiling-recipe/environment.yml`, `environment.yml` | Python 3.7.1, pandas 1.2.0, pycytominer @ 36241269 |

## Other code in the repository

| File | Role | Category |
|---|---|---|
| `datasplits/1.create-data-splits.Rmd` | the authors' recommended data splits (R) | not a figure; copied |
| `deep_profiles/utils/build_profiles.py` | builds DeepProfiler profiles | (x) |
| `run.sh` | runs CellProfiler (before our scope) | not copied |
