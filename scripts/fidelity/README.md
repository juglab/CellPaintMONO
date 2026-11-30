# Feature fidelity: test vs reference CellProfiler features

Compares two CellProfiler runs of the same pipeline on the same fields of view, for
example original images (reference) and MicroSplit-predicted images (test). Every
distance is read against two yardsticks measured on the same data: a shuffle noise
floor and the difference between two wells.

Implementation: `cellpaintmono/fidelity/`.

## Input

Two folders exported with ExportToSpreadsheet, each with `Image.csv` and one CSV per
compartment (default `Nuclei`, `Cells`, `Cytoplasm`). Images are paired on
`Metadata_Plate`, `Metadata_Well`, `Metadata_Site`; only images present in both runs
are compared.

## Run

Write a config (copy `configs/fidelity/example.yaml`; all options are
documented in `cellpaintmono/fidelity/config.py`), then:

```
python scripts/fidelity/run_all.py --config configs/fidelity/<exp>.yaml
sbatch scripts/fidelity/run_fidelity.sh configs/fidelity/<exp>.yaml
```

Steps can also run one at a time; `06_summary.py` needs the tables of steps 2 and 3.
`07_replicates.py` needs the perturbation of each well (see *Replicates* below) and is
skipped with a warning without it.
`--reference_dir`, `--test_dir`, `--output_dir` and `--test_label` override the
config, e.g. to compare several test series against one reference.

| Step | Question | Tables | Figure |
|---|---|---|---|
| `01_segmentation.py` | Are the same objects found? | `segmentation_per_image`, `object_pairs`, `primary_object_sizes` | `segmentation` |
| `02_agreement.py` | Does the same cell get the same values? | `agreement_per_feature`, `agreement_family`, `agreement_examples` | `agreement` |
| `03_distances.py` | Per image, how far do distributions move? | `distortion_*`, `multivariate_*`, `worked_example*` | `distortion`, `worked_example` |
| `04_profiles.py` | Do well profiles keep their identity? | `profile_*` | `profiles` |
| `05_spread.py` | Is cell-to-cell variation kept per channel? | `spread_ratios`, `spread_values` | `spread` |
| `06_summary.py` | Summary per feature group | `feature_group_summary` | |
| `07_replicates.py` | Do replicates still stand out from the other wells? | `replicate_sets`, `replicate_distances`, `replicate_summary` | `replicates/<group>_<perturbation>` |

Outputs go to `<output_dir>/tables/*.csv` and `<output_dir>/figures/*.{pdf,png}`.

## Methods

- **Features**: all numeric columns except bookkeeping (`Location`, `BoundingBox`,
  `Center`, `Orientation`, object numbers, parents, children) and helper images
  (`exclude_images`). Family from the column prefix; Zernike moments are a separate
  family. Channels from `Intensity_MeanIntensity_*` unless given.
- **Robust z-scores** (distances, profiles): reference median and 1.4826 MAD,
  clipped at ±10; features with zero reference MAD or > 5% missing values dropped.
- **Matching**: per image, Hungarian assignment of centroids on the full distance
  matrix, pairs beyond 8 px (nuclei) or 15 px (cells, cytoplasm) dropped. Per-cell
  agreement uses matched nuclei and the objects linked to them by `Parent_Nuclei`.
- **Agreement**: Spearman ρ per feature over matched objects (all features).
- **Distances**: per image and feature, Wasserstein-1 between reference and test
  cells (`d`) and its noise floor (mean of 10 label shuffles). Well yardstick: W1
  between reference cells of two wells minus its shuffle null, over all well pairs
  (or same-plate pairs, or a random subset). Per feature, `d` and noise are
  averaged over images; reported as `d / noise` and
  `(d - noise) / (well - well noise)`.
- **Multivariate**: PCA (30 components) fitted on reference cells; exact optimal
  transport (POT, Euclidean cost) per image with 100 shuffles for the noise floor and
  p-value; the same distance between wells as yardstick.
- **Profiles**: median robust z-score per feature and well over all compartments,
  standardised with the reference across-well mean and SD. Pearson correlation for
  identity retrieval, before and after removing the mean test minus reference
  offset; Spearman ρ of pairwise Euclidean well distances.
- **Spread**: SD over matched cells, test / reference, of the mean intensity and the
  within-cell Std per channel; median shift of the mean intensity.

## Replicates

Replicates are the wells of one perturbation within one group (cell line, plate,
...). Give a CSV with one row per well, e.g. the `wells_*.csv` lists built from the
plate maps:

```yaml
replicate_metadata: /path/to/wells_cpg0036.csv   # columns plate, well, group, perturbation, control
replicate_features: [Nuclei:AreaShape_Area, Cells:Intensity_MeanIntensity_Mito, Image:Count_Nuclei]
# replicate_sets: [EOS100097, EOS100017]         # a random choice of 6 non-control sets if omitted
```

A group must hold every plate-level condition that is not a replicate. cpg0000 has
two time points per perturbation type on separate plates, so use the annotated well
lists, which add `perturbation_type` and `time_h` from `experiment-metadata.tsv`
(batch `2020_11_04_CPJUMP1`; ORF plates appear again under the re-imaging batches):

```yaml
replicate_metadata: /path/to/wells_cpg0000_gene_subset_annotated.csv
replicate_group_column: [group, perturbation_type, time_h]   # 4 replicate wells per set
```

cpg0029 (one plate per group), cpg0036 (replicate plates R1 to R4 of one plate map,
one dose) and cpg0039 (dose in the perturbation name) need only `group`.

Without `replicate_metadata`, `replicate_column` (and `replicate_group_column`) are
read from `Image.csv`, e.g. when the CellProfiler run attached plate map metadata.

- **Figure**, one per set: per feature, the pooled values of all other wells of the
  group (filled grey) and each replicate well as its own histogram (one colour per
  well), for the reference and test run on the same bins. `Image:` features have a
  few values per well (one per site), drawn as ticks.
- **Distances**, per feature and series, in units of the reference spread of the
  group (1.4826 MAD, or SD for discrete features such as counts): W1 of each
  replicate well to the rest, and W1 between each pair of replicate wells.
  `separation` = median to rest / median between replicates; above 1 the
  replicates resemble each other more than the rest, i.e. the perturbation is
  visible in that feature. Compare reference and test separation.

## Scaling to large experiments

Per-image steps scale linearly with the number of images. The yardstick grows with
the number of well pairs: set `max_well_pairs` and consider `well_pairs: same_plate`.
`max_cells_multivariate` caps the cells per image for exact optimal transport.
