# cpg0029: profiling the two subset series

`run_profiling.sh` runs the pipeline's PROFILING step (`--profiling_input`) on the
5 plates × 2 subset series:

- Original (subset): CellProfiler on the raw images.
- MicroSplit (subset): CellProfiler on the `mmse` predictions.

Both use the authors' recipe settings in their pycytominer (commit 36241269, image
`pycytominer-36241269.sif`). Output goes to
`/project/cell_paint_mono/downstream_reproduction/cpg0029/profiles/profiling/<series>/<batch>/`.

- `samplesheet.template.csv` has one row per plate and series. `${CONFIG}` is filled in by the
  run script.
- Platemaps are the authors' (`2022_09_07_New_phenotypic_dye_testing_CDoT_Broad/metadata/platemaps`).
  All 5 plates use the same layout, S-C-7314-04-CMP-001.
- Excluded fields are taken from `data_for_unmixing/<set>_test/excluded_fovs.csv` where one
  exists. Only mitobrilliant has one: BR00122246 O01 site 1, which is blank.
- Config: `configs/profiling/cpg0029/cpg0029.yml` (the authors' Batch1 config), used for all
  batches.
  - The other batches' configs have the same settings. Only their on/off switches differ: in
    Batch2's config the negcon sections are switched off, although its published negcon
    files exist.
  - With this config our step remakes the published feature-selected profiles of all 5 plates
    exactly, starting from the published normalized profiles.

  | Plate | Features kept |
  |---|---|
  | BR00122246 and BR00122250 (Batch1) | 676 |
  | BR00122247 | 703 |
  | BR00122248 | 590 |
  | BR00122249 | 617 |

  The check outputs are in `downstream_reproduction/cpg0029/a2/fs_*`.
- The aggregation is a per-well mean with the image features that pycytominer `collate` adds,
  because the published per-well profiles are made that way. See
  `configs/profiling/README.md`.

The BR00122249 phase rule (drop "Phase" features, then select features again) is not in this
step. The authors ran it in a notebook, so `PhenotypicActivity_3way.ipynb` applies it with their
own function.
