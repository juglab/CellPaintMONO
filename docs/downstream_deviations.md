# Deviations from the authors' analyses and other fixes (three-way reproduction)

Every change made on top of the authors' code in the three-way notebooks, with what, why, how and how
to revert it. A copy lives in the hub (`cellpaintmono-hub/experiments/downstream_deviations.md`).
Newest first. IDs: `D-<dataset>-<n>`.

**Fix round of 2026-12-16** (verification of the four datasets, decided by the user on 2026-12-16).

- Repo state before: commit `804d776` plus the uncommitted working copies of that day; the code
  changes are uncommitted (`git diff` shows them, `git checkout -- <file>` reverts one).
- Outputs before: `/project/cell_paint_mono/downstream_reproduction/backups_before_fixes_2026-12-16/`.
  - `<dataset>_three_way.tar.gz`: the whole `three_way/` folder of each dataset.
  - `executed_notebooks.tar.gz`: every executed notebook of `examples/cpg00*/`.
  - `repo_HEAD.txt`, `repo_status.txt`.
- To revert one fix:
  1. Revert its code lines (listed under "How").
  2. Rebuild the named notebooks with the builder (always pass names).
  3. Rerun them, or restore the notebooks and `three_way/` folders from the backup.

"Before" and "after" numbers are seed-fixed results of the executed notebooks.

---

## cpg0000 (Chandrasekaran 2024)

### D-00-1: one feature list for both subsets in the mAP and similarity analyses

- **What.** Fig 4a/4b/4c (`1.0`), Ext. Data Fig 1 (`1.1-1.2`) and Fig 5a/5b (`4.visualize-similarities`)
  now read one shared list for Original (full) subset wells, Original (subset) and MicroSplit (subset):
  the published features that both subsets measure and that are finite in every subset well. That is
  598 of the 904, read from the subsets' `normalized_negcon` profiles. Original (full) is unchanged
  (904 published features).
- **Why.**
  - Before, each subset used its own feature selection:
    - `gene_subset`: Original (subset) 1,270, MicroSplit (subset) 1,393, only 985 shared;
    - `random_wells`: 1,291 vs 1,101, 850 shared.
  - So the two subsets were compared on different features.
  - This also contradicted the decision "main notebooks run the subsets on the published feature
    list" (2026-12-14). The plan's D2 said "own selection", so the two documents disagreed; D2 is now
    marked as superseded.
  - The UMAP (Fig 2) already used this list.
- **How.**
  - `three_way_cpg0000.py`: `analysis_features()` and `analysis_options()`. `use_run()` applies them
    when no loader options are given, and so does `inputs_summary()`.
  - `build_3way_notebooks.py`: text in `SERIES_MD` and in the notebook intros.
  - The cached `three_way/gene_subset/fig5b_thresholds.csv` was deleted so it is recomputed.
- **Effect** (rerun 2026-12-16). Fig 4a, % of reagents retrieved, mean over the 12 groups,
  `gene_subset` / `random_wells`:

  | Series | Before | After |
  |---|---|---|
  | Original (full), subset wells | 50.4 / 63.4 | 51.2 / 65.3 |
  | Original (subset) | 14.8 / 21.8 | 18.0 / 24.6 |
  | MicroSplit (subset) | 13.4 / 15.2 | 17.3 / 16.4 |

  - Median mAP: Original (subset) 0.53 → 0.59 and 0.51 → 0.53; MicroSplit (subset) 0.46 → 0.49 and
    0.51 → 0.52.
  - Fig 5b, CRISPR pairs above the 95th percentile, A549 / U2OS:
    - Original (subset): 9 / 14 % → 11 / 7 %;
    - MicroSplit (subset): 2 / 7 % → 2 / 14 %.

    With 44 pairs, one pair is 2.3 points, so this is noise.
  - "Original (full), subset wells" now also uses the 598 features, as the like-with-like reference.
- **Revert.** Make `use_run` call `make_loader(run, design, **loader_options)` again, and rerun 1.0,
  1.1-1.2, 4, 2 and key_figures.

### Tested, not changed

- **Illumination maps.** MicroSplit with the Original (subset) illumination maps changes the same-well
  agreement by almost nothing (median 0.48 → 0.49). Each series keeps its own maps (decision
  2026-11-23).
  - Scripts: `examples/cellprofiler_runs/illum_swap_test/` (uncommitted).
  - Output: `/project/cell_paint_mono/cellprofiler_runs/illum_swap_test/cpg0000/`.
- **Wells with fewer than 10 cells.** Dropping them before the mAP changes almost nothing (Original
  (subset) `gene_subset` 18 → 20 reagents retrieved; MicroSplit unchanged). Not applied.

---

## cpg0029 (Sivagurunathan 2025)

### D-29-1: "% retrieved" counts compounds only, out of 90 or 30

- **What.** Every three-way table or figure that gives a "% of compounds with corrected p < 0.05" (or
  a median mAP) now leaves out the DMSO group row (`Metadata_broad_sample == "control"`) and divides
  by the compounds: 90 (full) or 30 (subsets).
- **Why.**
  - The Fig 4 tables divided by every row, DMSO included (31 or 91), while Supp Fig 3 divided by 30
    or 90. Example: Standard CP, Original (subset) showed 67.7 % in one table and 70.0 % in the other.
  - The "same 30 compounds" line also counted the DMSO row in its numerator: Original (full)
    ChromaLive activity read 56.7 % instead of 53.3 %.
  - The paper defines the value as the share of compounds.
  - The authors' own function (`different_threshold_metric`) also counts the DMSO row, against a
    fixed 90. Their published values are kept and plotted as such (D-29-3); section 2 of
    `FractionRetreived_3way` still shows their function unchanged.
- **How.** `three_way_cpg0029.py`:
  - new helpers `compounds_only()` and `threshold_table()`;
  - applied in `seed_spread`, `retrieved_table`, `same_compounds_table`, `threshold_spread`,
    `same30_fraction`, `with_without_table`, `own_vs_published` and `corrected_table`.
  - Builder: `FractionRetreived_3way` section 3 uses `threshold_table` instead of rescaling the
    authors' ÷ 90 values.
- **Effect.**
  - Example: Original (full) ChromaLive + Hoechst activity 64.4 % → 63.3 %; its same-30 value
    56.7 % → 53.3 %.
  - The authors' row-number correction table now reads 57 of 90 → 66 of 90 (was 58 of 91 → 66 of 91).
  - Subset Supp Fig 3 values do not change (they were already out of 30).
- **Revert.** Remove the `compounds_only(...)` calls, and restore `per_n` (× 90 / n) in the builder.

### D-29-2: one published feature list for both subsets

- **What.** In the main (published-list) notebooks, a published feature is used only if both subsets
  measure it and it is finite in every well of both. Before, each subset dropped its own blank or
  infinite features. Per plate (250 / 246 / 247 / 248 / 249):
  - Original (subset) dropped 2 / 0 / 3 / 2 / 18;
  - MicroSplit (subset) dropped 8 / 7 / 9 / 5 / 18.
- **Why.** So the two subsets are compared on the same features. Most of the dropped features are
  image-quality, threshold and Manders features that are constant over the 12 DMSO wells (0/0 after
  normalisation).
- **How.** `prepare_published_inputs()` builds the per-plate list once for both subsets. In
  `published_features_dropped.csv`, the reason "left out in the other subset" marks features dropped
  only because of the other series.
- **Effect.** Only Original (subset) changes, because it loses the features that only MicroSplit
  had blank. MicroSplit (subset) is unchanged.
  - Activity: median mAP Standard CP after ChromaLive 0.97 → 0.99; the retrieved counts do not
    change.
  - Distinctiveness:
    - Standard CP: 22 → 25 compounds retrieved (73 → 83 %);
    - CP + MitoBrilliant: median 0.59 → 0.63;
    - Standard CP after ChromaLive: 0.51 → 0.55.
  - Fig 8 r², Original (subset): activity 0.599 → 0.561, distinctiveness 0.571 → 0.597.
  - Conclusions unchanged: MicroSplit lowers activity and distinctiveness on Standard CP after
    ChromaLive, and ChromaLive + Hoechst drops in both subsets.
- **Revert.** Restore the per-series loop of `prepare_published_inputs` (git) and rerun the nine main
  notebooks and key_figures.

### D-29-3: Supp Fig 3 shows the published line

- **What.** `FractionRetreived_3way` section 4 adds a dashed black line: the authors' function on
  their published aggregate files.
  - Activity panel: the values printed in Supp Fig 3, exactly.
  - Distinctiveness panel: about 2 points from the printed panel B, which matches neither published
    file.
- **Why.** The green Original (full) line is our rerun. Its activity p values differ slightly from
  the published ones (up to 4.5 points at p < 0.005), because the published `wrt_Control_woNAN`
  p values cannot be remade (`REPRODUCTION_CHECK.md` 3.2).
- **How.** `published_threshold_long()` and the `published=` argument of `fraction_figure()`.
- **Revert.** Drop the `published_lines` argument in the builder.

### D-29-4: extra result without the image-quality features (main results unchanged)

- **What.** `PhenotypicActivity_3way` and `PhenotypicDistinctiveness_3way` get a final, separate
  section. It reruns copairs for all three series on the same inputs without the
  `Image_ImageQuality_*` columns, into `three_way/<series>/published_features_no_image_quality/`.
  Everything above it keeps the authors' features.
- **Why.** With 12 DMSO wells, `Image_ImageQuality_PercentMaximal_OrigDNA` has almost no DMSO spread
  in MicroSplit (subset) on BR00122248, so a few wells reach 7,000–9,600 after normalisation (about
  60 in Original (subset)). This one feature drives most of the MicroSplit gap on that plate
  (activity retrieved 21 → 14; without it 21 → 21).
- **How.** `prepare_no_image_quality_inputs()`, `no_image_quality_table()`, and
  `with_no_image_quality()` in the builder.
- **Result.** Without image-quality features, MicroSplit (subset) on Standard CP after ChromaLive
  catches up with Original (subset):
  - activity: 46.7 % → 66.7 % retrieved (Original (subset) 70.0 %), median 0.71 → 0.98;
  - distinctiveness: 36.7 % → 66.7 % (Original (subset) 66.7 %).

  The other dye sets barely move. Distinctiveness median mAP rises in every series (e.g. Original
  (full) Standard CP 0.36 → 0.52).
- **Revert.** Remove the `with_no_image_quality(...)` wrappers in `PUBLISHED_NOTEBOOKS`.

### Notes corrected

- `REPRODUCTION_CHECK.md` and `NOTEBOOK_INVENTORY.md` said the Gallery feature-selected files "could
  not be remade". They were remade exactly in A2 (676 / 676 / 703 / 590 / 617 features, difference 0).

---

## cpg0036 (EU-OS bioactives)

### D-36-1: IMTM B1001 R4 plate swap undone in "Original (full), B1001 wells"

- **What.** In the like-with-like series "Original (full), B1001 wells", IMTM B1001 R4 takes the
  measurements of the published B1007 R4 rows at the same well (features and cell count). It keeps
  B1001's layout (compound, concentration, plate, batch, partner, well). 381 of the 383 wells have a
  B1007 counterpart. Original (full) (all plates) keeps the published files, so it still reproduces
  Table 1.
- **Why.**
  - The Gallery README (`IMTM/images/2022_03_31_Batch6_HepG2/images/README.txt`) says the B1001 R4
    and B1007 R4 plates were swapped in the lab. The images were corrected on 2026-02-19, after the
    published profiles were made.
  - Our R4 cell counts match published B1007 R4 (r = 0.98), not B1001 R4 (r = 0.12). All 54 of our
    R4 wells match best at the same B1007 well.
  - The swap lowered the IMTM B1001 percent replicating (46 % / 56 %), the per-well count scatter
    (r 0.87) and the Fig 3E reference.
- **How.** `three_way_cpg0036.py`: `SWAPPED`, `unswap()`, used by `restrict_to_subset()`.
- **Effect** (IMTM, "Original (full), B1001 wells", before → after):
  - Cell count per well, subset vs published: r 0.87 → 0.98 (Original (subset)) and
    0.87 → 0.98 (MicroSplit (subset)).
  - Percent replicating, cross-site notebook: 45.5 % → 90.9 % (Original (subset) 90.5 %).
  - Percent replicating, IMTM feature-selection notebook: 56 % → 95 %.
  - Compounds left after all filters: 9 → 18 (Original (subset) 18).
  - Non-replicating: 7 → 1.
  - Pairing after the filters: e.g. FMP–IMTM 33 → 56 %, IMTM–MEDINA 38 → 50 %.
  - The subsets themselves are unchanged. MicroSplit (subset) still trails (percent replicating
    63–67 %), so that gap is MicroSplit's own, not the plate swap.
- **Revert.** Make `restrict_to_subset` filter `full[full.Metadata_Plate == PLATE]` again.

### D-36-2: Fig 3E leaves out features that blow up in a subset

- **What.** For the Fig 3E map (fitted on Original (full), subsets placed in it), any of the 492
  cross-site features with a value beyond ±100 in any well of either subset is left out for all
  series. The map is fitted on the rest.
- **Why.** With 12 DMSO wells of 4 fields, some features have a DMSO spread of 0, so normalisation
  divides by about 1e-6, giving values up to 1e21. Each series' own feature reduction removes them
  (the authors' outlier cut-off of 100), but the fixed 492-feature list let them in.
  - Example: IMTM MicroSplit had 6 of the 492 blown up; its profile agreement with published was
    0.34, and 0.55 when clipped.
- **How.** `cross_site_comparison_3way`, Fig 3E cell (`blown`, `fit_table`).
- **Effect.** 10 of the 492 features were left out:
  - 3 for Original (subset), e.g. `Nuc_Granularity_16_DNA`, 33 wells, up to 3.6e17;
  - 7 for MicroSplit (subset), mostly `RadialCV_mito_tubeness`, up to 1.5e18.

  Median profile r to the published B1001 wells, IMTM: Original (subset) 0.81 → 0.89, MicroSplit
  (subset) 0.32 → 0.54 (with D-36-1). Other sites change by ≤ 0.02. MicroSplit is still placed
  1.5–2.2 map units from its published wells, against 0.2–0.3 for Original (subset).
- **Revert.** Restore `full_features = UTIL.get_feature_vector(HepG2_reduced[FULL])` and fit on
  `HepG2_Norm_Reduced_Median[FULL]`.

### D-36-3: Table 1 toxic count includes the missing compounds

- **What.** Column "toxic (Table 1 rule)" in the `3_Feature-Selection_Filters*_3way` Table 1 now adds
  the compounds with no profile, as the authors' `5_Missing_Toxicity` / `Missing_Toxicity_<SITE>`
  do. A new column, "of which missing", shows that part.
  - Original (full): the missing compounds are counted against the library annotation.
  - Subsets: they are counted against the subset design's compounds.
- **Why.** The column was labelled "Table 1 rule" but showed 159 / 98 / 110 / 79 / 91 next to the
  paper's 177 / 103 / 118 / 80 / 92.
- **How.** `tw.library_compounds()`, and the Table 1 cell of `fs_notebook()`.
- **Effect.** Original (full) is now 177 / 103 / 118 / 79 / 91, against the paper's
  177 / 103 / 118 / 80 / 92. MEDINA and USC have no missing compounds; the 1-compound gaps there
  are the published files (81 and 91 by the rule).
- **Revert.** Use `Toxic_conditions_1["Metadata_EOS"].nunique()` again.

### Builder

`build_3way_notebooks.py` now takes notebook names (`*.ipynb` arguments) and writes only those. With
no names it still writes all of them.

---

## cpg0039 (Garcia-Fossa 2025)

### D-39-1: AgNP plate 211008 normalised to Non-treated + lowest Ag100 in the subsets

- **What.** In both subsets, plate 211008 is normalised (mad_robustize, epsilon 0) to its 6
  Non-treated wells plus the 3 lowest-Ag100 wells, 9 wells in all. Before, only the 3 lowest-Ag100
  wells were used. Original (full) keeps the published file.
- **Why.**
  - The authors' notebook normalises each plate to the wells labelled `negcon`.
  - In their published Fig 3 file, every plate has 12 such wells: the 3 lowest-dose Ag40 wells, the
    3 lowest-dose Ag100 wells and 6 vehicle wells. On 211015 and 211020 the vehicle wells are the
    6 Non-treated wells. On 211008 they are the 6 DMSO wells, at the positions where the other
    plates have Non-treated.
  - The authors' own deposited platemap for 211008 (`platemap_agnp1`) marks the Non-treated wells as
    the controls. The two sources disagree, and the figure file looks like the wrong platemap was
    applied to 211008.
  - The subsets contain no DMSO or Ag40 wells, so with the figure file's labels, 211008 was
    normalised to only 3 wells. Its values blew up: the negcon spread of
    `Cytoplasm_Texture_Contrast_CorrPI_5_02_256` was 0.81 (Original (subset)) and 16.4 (MicroSplit
    (subset)), against 41–48 on the other plates. This drove most of the Fig 3B differences between
    the subsets, and the 5 worst-matching wells were all on 211008.
  - Decided by the user on 2026-12-16 ("option 1"), who asked for a report on whether this improves
    the results.
- **How.**
  - `three_way_cpg0039.py`: `agnp_normalized()` re-normalises 211008 from the `_augmented` per-well
    profiles. Re-normalising the stored profiles this way reproduces them exactly (largest relative
    difference 3e-16, all six subset plates). Also `agnp_negcon_counts()`.
  - Used by `prepare_published_feature_inputs()`, `joined_normalized()` and
    `profiling/prepare_figure_inputs.py`.
- **Effect (did it improve the results? yes).** Published-feature-list AgNP profiles, before →
  after.
  - Plate 211008, median similarity of the same well in Original (subset) vs MicroSplit (subset):
    0.08 → 0.48. The other plates moved from 0.52 / 0.55 to 0.60 / 0.57; part of that comes from
    the D-39-2 feature list.
  - Typical value size on 211008 (median |value|): 1.46 / 1.68 → 0.84 / 0.85, the same as on the
    other plates (0.8–1.0).
  - Features with a value beyond ±50 anywhere: 78 / 64 → 32 / 20.
  - Fig 3B fold changes of the paper's 8 features:
    - mean |Original (subset) − MicroSplit (subset)|: 2.6 → 0.9;
    - mean |subset − Original (full)|: 2.2 → 1.2 (Original (subset)) and 2.9 → 1.7 (MicroSplit
      (subset));
    - e.g. SpatialMoment: full −5.75; subsets −8.39 / −12.37 → −3.55 / −2.81.
  - Fig 3D feature range in MicroSplit (subset): −253 … 100 → −5.5 … 2.2.
  - Fig 3C stars: Original (subset) 3 → 4 doses, MicroSplit (subset) 3 → 3.
  - The subsets' own feature selection loses 64 / 73 → 12 / 15 features to the outlier rule.
  - With own features, MicroSplit's Fig 3C stand-in now shows the dose effect (3 doses; before: none).
  - What did not improve: the random-forest top-30 overlap with Original (full) (Original (subset)
    5 → 2, MicroSplit (subset) 3 → 5; tie-driven, noisy) and the t-SNE dose grouping (23 / 21 % →
    22 / 22 %).
  - So the 3-well normalisation was the main source of the AgNP differences between the two
    subsets. This supports the platemap error in the authors' figure file for 211008. It does not
    change Original (full), which the authors normalised to their (DMSO) labels.
- **Revert.** Make `agnp_normalized` return `_normalized_plate(...)` for every plate, then rerun
  `prepare_figure_inputs.py` and the notebooks.

### D-39-2: one published feature list for both subsets, every well kept, outlier rule applied

- **What.** In the published-feature-list version of the subsets, a published feature is left out of
  both subsets if:
  - it is blank in any well of either subset, or
  - either subset has a value beyond ±500 (the authors' `drop_outliers`, cut-off 500).

  Every well is kept. Removed by this rule (computed before the rerun):
  - AgNP: 3 features (339 → 336);
  - DILI: 10 features (456 → 446; 9 blank in Original (subset) B9/B10, 1 beyond 500).

  None of the paper's 8 Fig 3B features or the Fig 3C/3D features is removed.

  **Side effect, accepted by the user on 2026-12-17:** the UMAP/HDBSCAN placement maps (section 4 / 2a) are now
  fitted on Original (full) with the 446 features both subsets use. UMAP lays out the 446-feature map
  differently from the authors' 456-feature map (points move by up to 27 units). Section 3 still
  shows the authors' map, unchanged.

  | Placed-map result | Before | After |
  |---|---|---|
  | Original (full), 5 plates, same-treatment neighbour | 34.2 % | 31.5 % |
  | HDBSCAN ARI, Original (full) 3 plates | 0.374 | 0.360 |
  | HDBSCAN ARI, Original (subset) | 0.160 (97 wells) | 0.312 (99 wells) |
  | HDBSCAN ARI, MicroSplit (subset) | 0.284 | 0.294 |

  The alternative was the old way: keep the authors' exact map and drop B9/B10 from Original
  (subset) only.

  **Decision (user, 2026-12-17): keep the refit 446-feature map (option 1).** Reason: all three
  series are then placed with the same features and the same wells, and the authors' exact map
  is still shown in section 3. To go back to option 2, see Revert below.
- **Why.**
  - Before, a blank feature removed the wells instead. Original (subset) lost etoposide 1 and 10 µM
    on 220607 (B9, B10), while MicroSplit (subset) kept them.
  - Imposing the published list skipped the authors' outlier rule, so values up to 7,128 (Original
    (subset)) and 238,938 (MicroSplit (subset)) stayed in.
- **How.** `_shared_usable()`, `prepare_published_feature_inputs()` and `published_features_dropped()`,
  plus `umap_place()` (features shared by all series).
- **Revert.** Restore the per-series AgNP/DILI blocks of `prepare_published_feature_inputs` and
  `feats = features(full_df)` in `umap_place` (git).

### Text corrections

- "B9/B10 have no vesicles" was wrong.
  - The wells have 5,864 and 6,373 vesicles (Original (subset)).
  - A cell's mean vesicle Zernike value is blank if any of its vesicles has none. Only about 9 % of
    cells (MicroSplit 23 %) get a value, and none in B9/B10.
  - Corrected in the builder (`DILI_SERIES_MD`), in `prepare_figure_inputs.py` and in
    `docs/downstream_reproduction_plan.md`.
- Fig 4E/4F notebook: new tables show the ties at the top-100 cut (how many features have any
  importance, how many share the rank-100 value), and the overlap of the matching features between
  series.

### Noted, not changed

- `REPRODUCTION_CHECK.md` says our AgNP remake gives 338 of 339 published features (a tie between
  two identical columns). The verification agent got 339 of 339 from the cached remade table (values
  to 5e-13). The two disagree, probably by column order at the tie; not resolved, no result depends
  on it.
- The Fig 3B Venn (22 / 8 / 22) cannot come from the deposited profile file by any Morpheus setting
  tried. This is a defect in the paper's figure, not in our reproduction.
- pyComBat on 3 batches of 30 wells changes the subsets' profiles much more than the full data's.
  Not tested further.
