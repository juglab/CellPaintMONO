# Profiling configs (one folder per dataset)

The PROFILING step (`subworkflows/local/profiling`) turns per-cell CellProfiler measurements
into per-well profiles with the paper's own pycytominer steps. Each dataset has one config in
the **Broad profiling-recipe format** (the format cpg0000 published), read by
`bin/pycytominer_step.py`.

**Where the settings come from, in this order:** (1) a config file the authors published, used
unchanged (kept in `<dataset>/authors/` with a SOURCE.md); (2) the authors' code, each setting
copied with the notebook cell it comes from; (3) the paper's methods text. Every setting is then
checked: the step run on the authors' published per-cell data must give their published
profiles (plan task A2).

## Format

The first YAML document is the pipeline (recipe keys: `aggregate`, `annotate`, `normalize`,
`normalize_negcon`, `feature_select`, `feature_select_negcon`, `options`). Added keys:

| Key | Meaning |
|---|---|
| `based_on: <file or list>` | start from these files (relative to this config), then override section by section. Lets us use the authors' files unchanged. |
| `normalize*.samples` | pycytominer `samples` query; default as the recipe: `all` for `normalize`, `Metadata_control_type == 'negcon'` for `normalize_negcon` |
| `feature_select*.samples`, `na_cutoff`, `corr_threshold`, `corr_method`, `freq_cut`, `unique_cut`, `outlier_cutoff`, `blocklist_file` | pycytominer `feature_select` arguments the recipe leaves at their defaults |
| `drop_features: {perform, pattern}` | drop feature columns matching a regular expression after normalisation (e.g. cpg0029's Phase features) |

`aggregate` and `annotate` always run; later steps run when `perform: true`. The platemap,
external metadata and excluded fields of view of each plate come from the profiling samplesheet
(`assets/schema_profiling_input.json`), not from the recipe's folder layout.

## pycytominer version matters

Each dataset runs in a container with the paper's pycytominer version
(`params.pycytominer_container`, images from `containers/pycytominer-*.def`). One known
difference: up to 0.2.0 every feature-selection operation sees all features and the union is
dropped; from 1.0.1 on (commit b789165, Dec 2022) the operations run one after another on the
features still kept. `*_dropped.csv` (which rule removed each feature) follows the version in use
and is checked against the real result on every run.

| Dataset | Config | pycytominer |
|---|---|---|
| cpg0000 | `cpg0000/cpg0000.yml` (authors' files, all steps on, mean aggregation) | commit 36241269 |
| cpg0029 | `cpg0029/cpg0029.yml` (authors' recipe config of Batch1 for all 5 plates, mean aggregation with collate's image features) | commit 36241269 for the profiles; the BR00122249 phase rule ran in a notebook with 1.x before 1.7 |
| cpg0036 | to do (A2) | 0.2.0 |
| cpg0039 | to do | 0.2.0 (checked in A3) |

## Aggregation: the published per-well profiles are means

For cpg0000 and cpg0029 the published `<plate>.csv.gz` is not the recipe's `aggregate` output but
the file pycytominer's `collate` wrote when it built the plate's SQLite backend. `collate`
hardcodes `aggregation_operation="mean"` and adds the image features of the categories
Granularity, Texture, ImageQuality and Threshold, whatever the config says. Checked on well A01:
cpg0000 BR00116991 Cells_AreaShape_Area published 4302.6, mean of its 1,000 cells 4302.58,
median 3876; cpg0029 BR00122250 published 2921.0, mean of 3,121 cells 2921.05, median 2680.
The dataset configs therefore set `aggregate.method: mean`.
