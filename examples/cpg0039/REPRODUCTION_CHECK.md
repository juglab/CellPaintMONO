# cpg0039: reproduction of the published numbers on Original (full) (task A3)

Every working copy (`examples/cpg0039/*.ipynb`) was run with env `cpm-cpg0039` on the published
profiles (`DATA.md`), 2026-12-13. "Published" = the paper (MBoC 36:mr7, 2025; values read from the
text or the figure) or the authors' saved notebook outputs. Derived tables:
`/project/cell_paint_mono/downstream_reproduction/cpg0039/original_full/` (`feature_importance/`, `checks/`).

PASS = identical (or identical to the printed precision); DIFF = differs, size and cause given.

## Summary

| Figure / number | Published | Ours | Result |
|---|---|---|---|
| pycytominer version (feature selection) | see below | 0.2.0 reproduces the Fig 4 inputs exactly | **PASS with 0.2.0** (1.0.1 also on DILI; differs on 1 Acidification file) |
| Fig 2A/2B t-tests (Total intensity) | p = 9.405e-03, 1.347e-03 (0.5 h), 3.234e-04 (4 h) | same | **PASS** |
| Fig 2 extra cells (Cytoplasm mean AO-Red, not in the paper) | p = 1.38e-03, 1.56e-02; 3.68e-04, 0.767 | 0.532, 0.129; 0.303, 0.927 | **DIFF** (see notes) |
| Fig 2C (ring lines) | figure | cell fails: `annotated` undefined | **cannot run** as deposited |
| Fig 3A t-SNE (`tSNE.ipynb`, 10 saved figures, 72–90 wells each, plus divergence curves) | saved plotly coordinates | identical (Procrustes disparity 0.0000, distance rank correlation 1.0000 for all 10; printed arrays identical) | **PASS** |
| Fig 4A UMAP (`UMAP_Plots.ipynb`, last 3D figure, 219 wells incl. Non-treated) | saved plotly coordinates | same picture: disparity 0.012, rank correlation 0.991 | **PASS up to rotation/scale** |
| UMAP coloured by DILI severity class (`UMAP_Plots.ipynb` cells 11 and 15) | saved figures | `TypeError: unexpected keyword argument 'dili_score_color'` | **cannot run** as deposited (see notes) |
| Fig 3B random forest, Ag100 | 8 published features all in RF top 30; accuracies 1.0 / 1.0 | 8 / 8 in top 30 (8f3e508 helper); accuracies 1.0 / 1.0 | **PASS** |
| Fig 3B random forest, Ag40 | 12 published features | 12 / 12 in RF top 30 | **PASS** |
| Fig 3B Morpheus ∩ RF (number of matching features) | Ag100: 8 (Venn 22 / 8 / 22); Ag40: 12 | Ag100: 18 (5 of the 8); Ag40: 16 (11 of the 12) | **DIFF**: Morpheus list not reproducible (see notes) |
| Fig 3B bars (fold change of the 8 features) | order Entropy_20 > MassDisplacement > Entropy_5 > Granularity_6 > Contrast_5 > IntegratedIntensity > Solidity > SpatialMoment; ≈ +5.7 … −5.8 | 5.70, 5.48, 4.22, 3.85, 3.18, 2.50, 1.75, −5.75 (same order) | **PASS** (bar lengths match the figure to reading precision) |
| Fig 3C stars (Cytoplasm_Texture_Entropy_CorrPI_20_03_256) | * at 0.069, 0.139, 0.278, 0.556, 1.111 µM | significant at exactly those doses (t-test and Mann–Whitney) | **PASS** (significance); star *count* differs, see notes |
| Fig 3D stars (Nuclei_AreaShape_SpatialMoment_1_3) | * at 0.139, 0.278, 0.556, 1.111 µM | significant at exactly those doses (both tests) | **PASS** (significance) |
| Fig 4E random forest (deposited `random_forest_iterations.ipynb`) | saved table of top-30 features and importances, accuracies | identical (whole printed table and all 14 accuracies) | **PASS** |
| Fig 4E subgroup %, 5 plates | 6 drugs × 6 groups (figure) | amiodarone, etoposide identical; others within 1–6 points | **PASS for 2 drugs, DIFF ≤ 6 points for 4** |
| Fig 4F etoposide increased / decreased | 24/57/10/10, 12/42/46 | identical | **PASS** |
| Fig 4F orphenadrine | inc 16/40/20/8/4/12, dec 24/36/4/8/16/12 | inc 15/37/19/7/4/19, dec 23/38/4/8/15/12 | **DIFF ≤ 7 points** |
| Supp. S12 (text): AO-Red share amiodarone 52 %, lovastatin 90 %; amiodarone ∩ lovastatin 30 % | 52, 90, 30 | 52.0, 87.3, 30.0 (of amiodarone's) | **PASS, PASS-ish (3 points), PASS** |
| "5-fold increase" of Cytoplasm_AreaShape_Perimeter for etoposide (text) | 5 | 8.98 (median robust-z difference) | **DIFF** (unit unclear; Supp. S14D not checked) |
| Fig 4A–4C UMAP (HDBSCAN notebook's saved 3D coordinates, 187 wells) | printed array | same picture after a similarity transform: Procrustes disparity 0.0036, rank correlation of all pairwise distances 0.997 | **PASS up to rotation/scale** (coordinates machine-dependent) |
| Fig 4B HDBSCAN composition | orphenadrine own class, etoposide own class, amiodarone + lovastatin same class (text; saved output) | same three groupings; label numbers permuted (paper class 1 = our 2, 2 = our 0) | **PASS** (labels are arbitrary) |
| Fig 4B scores (saved output) | ARI 0.229, AMI 0.388; clustered: ARI 0.295, AMI 0.529; 81.8 % clustered; k-means ARI 0.241, NMI 0.338 | 0.221, 0.361; 0.302, 0.505; 79.1 %; 0.245, 0.345 | **DIFF** (small; follows from the UMAP coordinates) |

## Notes, causes and decisions

### pycytominer version (0.2.0 vs 1.0.1), checked as the coordinator asked
`checks/feature_select_version_check.py` runs the authors' feature selection
(`2_AggAnnNormFeat.ipynb` cell 28: correlation, variance, drop NA, outliers 500) on every published
*normalised* file that has a published *selected* counterpart, in both versions (envs
`cpm-cpg0039` = 0.2.0, `cpm-cpg0039-1.0.1`). Results (`original_full/checks/feature_select_pycytominer_*.csv`):

| Input → published | features | 0.2.0 | 1.0.1 |
|---|---|---|---|
| 2022 DILI normalized_negcon → `agg_median_normalized_negcon_feature_select` | 390 | identical list and values | identical |
| 2022 DILI normalized (all wells) → `agg_median_normalized_feature_select` | 350 | identical | identical |
| 5-plate DILI `normalized_to_negcon` → `..._feature_selected` (**the Fig 4 input**) | 456 | identical list and values (max diff 0) | identical |
| 2023 DILI normalized_negcon / normalized | 403 / 372 | 4 / 1 swaps | same swaps |
| Acidification AO normalized_negcon / normalized | 408 / 425 | published has 5 more | 1.0.1 also keeps 1 extra (`Cells_RadialDistribution_ZernikePhase_AOPI_8_0`) |
| Acidification LT normalized | 326 | 1 swap + 5 more in published | same |

- **0.2.0 reproduces every file that can be reproduced; 1.0.1 gives the same on all DILI files but
  one extra feature on Acidification AO negcon.** The environment therefore uses 0.2.0 (the
  authors' `environment.yml`), not 1.0.1 (`requirements.txt`). The sequential-vs-union change in
  1.0.1 makes no difference on the DILI data.
- The 2023 "swaps" are pairs of perfectly correlated features (`InertiaTensor_0_1` vs `_1_0`,
  `Cells_` vs `Cytoplasm_AreaShape_BoundingBoxMaximum_X`, `Cells_Number_Object_Number` vs
  `Cytoplasm_Parent_Nuclei`): which one survives the correlation filter depends on column order, so
  the published 2023 files were probably made from a table with a different column order. Same in
  both versions.
- The Acidification published files contain 5 intensity / count features the filter removes
  (`Cells_/Cytoplasm_Intensity_{Integrated,Mean}Intensity_AOPI`, `Cells_Children_Vesicles_Count`;
  LT: the `OrigLT` equivalents): they were added back by hand (the Fig 2 notebook uses them).
- Which normalisation produced the figure files: the file names say negcon
  (`..._normalized_negcon_...`, `..._normalized_to_negcon_...`), and the negcon-normalised input
  reproduces them exactly, so cell 24 (negcon) was the one used. For the AgNP figure file the
  negcon set is Non-treated (12 wells) + the lowest Ag40 and Ag100 dose (`DATA.md`); its
  normalised input is not published, so that file was not re-derived.

### Fig 3B: the random-forest helper version, and why the published 8 features do not reproduce
- The figure notebooks were run with `random_forest_utils` **@ 8f3e508** (75/25 split with
  `random_state=42` in each iteration). Proof: the notebooks unpack four return values and print
  "Mean Testing Accuracy"; the HEAD helper (ed1ae52) returns three and fails. The working copies
  import the pristine 8f3e508 file (`# CellPaintMONO:` version fix). With it **all 8 published
  Ag100 features and all 12 published Ag40 features are in the RF top 30**; with the HEAD helper only
  7 of 8 (Solidity drops out). This explains part of the earlier "19 instead of 8" result, which
  used the HEAD helper.
- The Morpheus half does not reproduce with any setting tried (`Morpheus_marker_selection.ipynb`,
  `checks/fig3B_selection_settings.csv`): Welch or pooled t, pyComBat or pre-pyComBat file, lists of
  15 + 15, 30 by |t| or 30 + 30 all give 16–26 matching features, never 8. In the pyComBat file
  three of the 8 published features rank 26th, 27th and 34th by |t|, while 13 other features of the
  RF top 30 rank higher, so no top-30 Morpheus list from these data intersects the RF list in
  exactly those 8. The Morpheus input or settings of the authors' web session therefore differed
  from the published profile file; they were not recorded. As planned (gap 9 in the plan), the
  later three-way Fig 3B uses the paper's 8 features as the fixed list, plus our own re-selection.
- The Morpheus lists written for `Compare_RandomForest_Morpheus.ipynb` use 15 + 15 (30 per list,
  as the published Venn); they come from Morpheus's own code run in Node (`morpheus/SOURCE.md`).

### Fig 3C/3D
No deposited notebook; `Fig3CD_statistics.ipynb` calls the authors' `feat_stat.plot_and_stat`
unchanged. Its normality test picks Mann–Whitney for both features (the paper's Methods say
Mann–Whitney; the figure legend says t-test). Either test gives significance at exactly the
published doses. The published panels show a single `*` on every significant dose, whereas
statannotations' default star format gives `*` to `****` by p value (ours: up to `****`), so the
authors used a different star setting or edited the figure. Negative control = the 18 Non-treated
wells.

### Fig 4E/4F
- The deposited RF notebook (`random_forest_iterations.ipynb`, 8f3e508 helper, top 30) reproduces
  its saved output **exactly**.
- The 4E/4F percentages, however, are reproduced best with the **HEAD (ed1ae52) helper** (fit on all
  wells), top 100, Morpheus 50 + 50: amiodarone and etoposide identical in all six groups,
  etoposide 4F identical, amiodarone AO-Red 52 % and amiodarone ∩ lovastatin 30 % identical; the
  8f3e508 helper is further off (max 16 points). So Fig 3B and Fig 4E were made with different
  versions of the same helper (4E after 2024-03-08). Remaining differences (cyclophosphamide
  texture 43 vs 49, lovastatin area-shape 11 vs 6, orphenadrine 4F up to 7 points) are 1–3
  features out of ~50 and are plausibly the scikit-learn version (authors' unknown at that date)
  or Morpheus tie-breaking; not resolved.
- D5 side view (Original (full) restricted to the 3 imaged plates, same code): shares move by up to
  30 points (e.g. etoposide AO-Red 4 % vs 12 %, lovastatin AO-Red 62 % vs 87 %). The two 2023 plates
  matter for 4E; the three-way figure will show both.

### Fig 2 (category (c), check only)
The three t-tests of the published panels 2A/2B (Total intensity = cell count × mean vesicle
integrated AO-Red) match the saved outputs to all printed digits. The two extra cells on
`Cytoplasm_Intensity_MeanIntensity_AOPI` do not: their saved outputs carry execution counts that
clash with the cells before them (two cells numbered 17), i.e. they were run in another session,
probably on a different input; these p values are not in the paper. Fig 2C cannot run: the variable
`annotated` is never defined in the deposited notebook (it was run with `--allow-errors`; the
NameError is visible in the output).

### t-SNE and UMAP
- `tSNE.ipynb` (83 min on the login node) gives the same coordinates as the saved outputs in all 10
  figures: t-SNE with `random_state=42` is fully repeatable here.
- `UMAP_Plots.ipynb`: UMAP (100 runs averaged, umap-learn 0.5.3) is not bit-repeatable across
  machines (numba threading), but the picture is the same: the last 3D figure (219 wells) has
  Procrustes disparity 0.012 and distance rank correlation 0.991 against the saved one; the HDBSCAN
  notebook's 187-well 3D coordinates give 0.0036 / 0.997.
- The first four saved figures of `UMAP_Plots.ipynb` have 187 points (Non-treated left out), but the
  deposited code keeps Non-treated (`'Non-treated 0'` is commented out in `filter_out`), so they
  came from an earlier state of the notebook; ours have 219 points and are not compared.
- Cells 11 and 15 call `plot_tsne(..., dili_score_color=True)` / `plot_umap_3d(..., dili_score_color=True)`.
  No commit of `scripts_notebooks_fossa` has ever had that argument (checked with
  `git log -S dili_score_color --all` on the clone), so the authors used an unpublished local
  version of `combat_util.py`. Left unchanged; the notebook is run with `--allow-errors` and the
  two severity-coloured figures are missing. The UMAP coordinates themselves do not depend on it.

## Changes made to the authors' notebooks (all marked `# CellPaintMONO:`)
- File pickers / Windows paths → published file paths on `/project`; outputs → `downstream_reproduction/cpg0039/original_full/`.
- `sys.path` → `original_notebooks/` (pristine copies).
- `Random_Forest.ipynb`, `random_forest_iterations.ipynb`: import the 8f3e508 helper (version fix, reason above).
- `Compare_RandomForest_Morpheus.ipynb`: Windows path separators → `os.path.join`.
- `savefig(...)` lines commented out (no figure files until the user approves).
- Nothing else; every analysis line is the authors'.
