# cpg0036 (Wolff 2025, EU-OPENSCREEN bioactives): inventory of the authors' notebooks

Source: `schmiedc/EU-OS_bioactives` @ 3e2c351 (pristine copies in `original_notebooks/`).
Every notebook reads files by pattern from one project folder (`results/`, `revision_results/`,
`annotations/`, `aggregated_data/`) and takes the newest match. The published copy of that folder
is Zenodo 14776021 `Profile_Analysis_Results.zip` (see `DATA.md`).

**Our subsets** (both Original (subset) and MicroSplit (subset)): plate B1001 only, replicates R1 to R4,
at each of the 5 datasets (FMP U2OS, FMP/IMTM/MEDINA/USC HepG2); per plate 38 to 40 compounds,
12 DMSO, 2 nocodazole, 2 tetrandrine wells (FMP U2OS R1: no positive-control wells), fields
2/4/6/8 of 9. The full data have 7 plates x 4 replicates, 2,464 compounds.

Categories: **(a)** runs on our subsets and means something; **(b)** runs, but the subset is too small
to mean much; **(c)** needs data the subsets do not have (or data nobody deposited);
**P** = profiling step (reference for the A2 check; feeds every analysis).
All 38 non-empty notebooks have a working copy in this folder (same sub-folders) and were run on the
published data (results in `REPRODUCTION_CHECK.md`). All ran to the end except where an input was never
deposited: `Annot_file`, `Percent_Matching`, the percent-matching part of `cross_site_comparison`
(cells 56+), and `Nocodazole_Compounds(_U2OS)` (from cell 3).

## Profiling notebooks (per site)

| Notebook | Paper output | Reads | Writes | Cat. |
|---|---|---|---|---|
| `Analysis_FMP/1A_Collect_U2OS.ipynb` | none (collect) | `aggregated_data/FMP_U2OS/*_CP_Profiles_Aggregated.csv` (28 plates), `annotations/*Annotation_Bioactives_U2OS_Corrected.csv` | `results/*_FMP_U2OS_raw.csv`, `_raw_missing_wells.csv` | P |
| `Analysis_FMP/1B_Collect_HepG2.ipynb` | none (collect) | `aggregated_data/FMP_HepG2/`, `*Annotation_Bioactives_HepG2.csv` | `*_FMP_HepG2_raw.csv`, `_raw_missing_wells.csv` | P |
| `Analysis_IMTM/1_Collect_IMTM_HepG2.ipynb`, `Analysis_MEDINA/1_Collect_MEDINA_HepG2.ipynb`, `Analysis_USC/1_Collect_USC_HepG2.ipynb` | none (collect) | `aggregated_data/<SITE>_HepG2/`, `*Annotation2_IMTM_HepG2.csv` / `*Annotation_MEDINA_HepG2.csv` / `*Annotation_USC_HepG2.csv` | `*_<SITE>_HepG2_raw.csv`, `_raw_missing_wells.csv` | P |
| `Analysis_FMP/2_Normalization.ipynb` (both FMP cell lines), `Analysis_IMTM/2_Normalization_IMTM_HepG2.ipynb`, `Analysis_MEDINA/2_Normalization_MEDINA_HepG2.ipynb`, `Analysis_USC/2_Normalization_USC_HepG2-Copy1.ipynb` | Methods (normalisation) | `*_raw.csv` | `*_norm.csv` (pycytominer 0.2.0 `mad_robustize`, DMSO, per batch x plate), `*_norm_median_full.csv` (consensus) | P |
| `Analysis_FMP/3_Feature-Selection_Filters.ipynb` (both FMP lines) | Table 1 (low active, non-replicating, after filtering), Fig 4C, 4D, S5A/S5B (percent replicating), Suppl_FeatureReduction_FMP_*.txt, Suppl Table 4, ProfileViz files (Fig S4) | `*_FMP_<line>_norm.csv` | `_Features.csv`, `_norm_reduced_Median_Cell-Number.csv`, `ProfileViz/…`, `_low-active.csv`, `_non-replicating.csv`, `_norm_reduced_filtered(_median).csv` | P + (b) |
| `Analysis_<IMTM,MEDINA,USC>/3_Feature-Selection_Filters_<SITE>_HepG2.ipynb` | Table 1 rows, Fig S5C–E, Suppl_FeatureReduction_<SITE>_HepG2.txt | `*_<SITE>_HepG2_norm.csv` | as above | P + (b) |

Feature reduction itself (`utility_functions.feature_reduction`) runs on the subset (a), but the
filters after it are (b): the toxicity cut-off is "median - 2.5 SD of the whole dataset", the
induction (activity) filter needs DMSO MADs, and percent replicating compares each compound's
4 replicates against a null of random compounds, which with ~40 compounds per site is a small pool.

## Analysis notebooks

| Notebook | Paper figure / table | Reads | Cat. | Why |
|---|---|---|---|---|
| `CellNumber.ipynb` | **Fig 3A** (cell 27, histograms), **Fig 3B** (cell 33, control box plots), Table 1 median / MAD cell count (cells 22–26), Fig S1 (cell 44, pairwise cell-count correlation), `_CellNumber_all_box.pdf` (cell 20, not in the paper) | five `results/*_norm.csv` (`Metadata_Object_Count`) | **(a)** for 3A/3B and median/MAD (with the D3 rule: as measured and x 9/4); S1 (b) (~40 compounds per site) | per-well counts exist in the subset; 4 of 9 fields |
| `Revision/CrossSiteComparison/cross_site_comparison.ipynb` | **Fig 3E** (cell 18, UMAP of the 4 HepG2 sites, 492 features), Fig S9 (same UMAP), Fig S8A–F (percent pairing between sites, cells 23–28), Fig S8G–L (percent matching across sites, cells 56+) | four HepG2 `results/*_norm.csv`, `2022-05-13_MOA_Broad.csv` (project root) | **(a)** for 3E as a projection (D4: map fitted on full, subsets placed in it); (b) for pairing (40 compounds); (c) for matching (MOA file not deposited) | |
| `Revision/CrossSiteComparison/Percent_Rep_Match_Modality.ipynb` | Fig 3D | nothing: percent matching / pairing values typed in by hand | (c) | plot of hand-typed numbers from `cross_site_comparison` |
| `Revision/PercentMatching/Percent_Rep_Match.ipynb` | Fig 3C | nothing: percent replicating / matching typed in by hand | (c) | hand-typed numbers |
| `Revision/PercentMatching/Percent_Matching.ipynb` | Fig S5F–J (percent matching per dataset) | `*_norm_reduced_filtered_median.csv`, `*_FMP_U2OS_norm_median_full.csv`, `2022-05-13_MOA_Broad.csv` | (c) | MOA file not deposited; needs >= 2 compounds per MOA, not available among ~40 |
| `Revision/PercentMatching/Annot_file.ipynb` | makes `*_MOA_Broad.csv` (input of the two above) | `create_MOA/Repurposing_Hub_export.txt`, `EUOS_pdid.csv`, `pd_export_02_2024_2464_compounds_standardized.csv` | (c) | none of its inputs were deposited |
| `Analysis_FMP/4_Comparison_Cell_Lines.ipynb` | Fig 4A (feature overlap), compound overlap, Fig 4E / S9A (percent pairing U2OS vs HepG2) | `*_FMP_<line>_norm_reduced_filtered_median.csv` | (b) | ~40 shared compounds |
| `Analysis_FMP/5_Missing_Toxicity.ipynb` | Table 1 toxic (FMP), Fig 4B (toxic overlap), earlier versions of 3A/3B (`_FMP_CellNumber*.pdf`), missing compounds | `*_FMP_<line>_norm.csv`, `_norm_median_full.csv`, annotation | (b) | toxicity cut-off from the whole dataset |
| `Revision/UMAP_AllSites/Missing_Toxicity_<IMTM,MEDINA,USC>.ipynb` | Table 1 toxic for the 3 sites | `*_<SITE>_HepG2_norm.csv`, `_norm_median_full.csv`, U2OS annotation | (b) | same |
| `Revision/FeatureSelection_AcrossCellLines/3_Feature-Selection_Filters.ipynb` | Fig S10 inputs (feature selection on U2OS + HepG2 combined) | two FMP `*_norm.csv` | (b) | |
| `Revision/FeatureSelection_AcrossCellLines/4_Comparison_Cell_Lines.ipynb` | Fig S10A (percent pairing), Suppl Table 5 | `revision_results/*_norm_reduced_filtered_median.csv`, annotations | (b) | |
| `Revision/FeatureSelection_AcrossCellLines/UMAP_Viz_AcrossCellLines.ipynb` | Fig S10B (UMAP of both cell lines) | FMP `*_norm.csv`, `revision_results/*_FMP_U2OS_HepG2_Features.csv`, `*_EOS_Pairing_Compouds.csv`, annotations | (c) | UMAP over all compounds; subset only as a projection |
| `Revision/Correlation_PosControls/Correlation_PosControls.ipynb` | `QC_Correlation_Controls.pdf` (Zenodo; correlation of positive controls per plate and replicate) | five `*_norm.csv` and `*_norm_reduced_filtered.csv` | (a) for plate B1001 | per-plate control wells are in the subset |
| `Batch_QCViz.ipynb` | Fig S6A–D, S7A–F (UMAP per plate / replicate) | five `*_norm_reduced_filtered.csv` | (c) | colour by plate needs 7 plates; subset has one |
| `UMAP_Viz.ipynb` | Fig 5A–F, S11 (FMP UMAPs: toxic, low active, tubulin, controls) | FMP `*_norm.csv`, `_non-replicating`, `_low-active`, `_toxic_all`, annotations | (c) | all 2,464 compounds |
| `Revision/UMAP_AllSites/UMAP_Viz_<IMTM,MEDINA,USC>.ipynb` | Fig S13 | site `*_norm.csv`, filters, annotations | (c) | all compounds |
| `Revision/UMAP_Senescence/UMAP_Viz.ipynb`, `UMAP_Viz_U2OS.ipynb` | Fig 6C–E (and senescence UMAP files) | FMP `*_norm.csv`, filters, annotations | (c) | all compounds |
| `Revision/CheckIndividualCompounds/Nocodazole_Compounds.ipynb`, `Nocodazole_Compounds_U2OS.ipynb` | Fig S12A–D | `compound_analysis/<line>_nocodazole_cluster.csv` + FMP results | (c) | cluster files come from a manual lasso selection on a UMAP and were not deposited |
| `Revision/CheckIndividualCompounds/Tubulin_U2OS.ipynb` | makes `U2OS_nocodazole_cluster.csv` | — | (c) | empty (0 bytes) in git; the Zenodo copy is an interactive lasso selection |
| `Characterize_Bioactive.ipynb` | Fig 1A–D, Suppl Tables 1–2 | compound annotations only | not image data | unaffected by MicroSplit; run on full only |

## Paper items with no notebook

- **Table 2** (dead cells in controls, FMP): needs per-cell data, which was never deposited. Not reproducible.
- **Per-cell HBOS filter** and per-well median (Methods p. e4): code not in the repository nor in Zenodo 14776021 (checked every file of all 7 zips). The aggregated profiles are already filtered.
- Fig 6A/6B (senescence parameters): Zenodo `Profile_Analysis_Figures/senescence_figure/data senescence *.csv` + SVG; no notebook makes them.
- Fig S2, S3 (example images), Fig S4 (Morpheus heat maps of the `ProfileViz` files): made outside Python.
