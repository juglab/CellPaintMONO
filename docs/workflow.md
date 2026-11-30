# Nextflow workflow

The workflow runs the CellProfiler pipelines in `cellprofiler_pipelines/` headlessly and
passes the exports to the CellPaintMONO feature fidelity analysis. It can also compare the
headless exports with existing exports of the same images, for example from the
CellProfiler GUI.

```
samplesheet ──> CELLPROFILER_ILLUMINATION (per series and plate)
            └─> CELLPROFILER_ANALYSIS (per field of view) ──> MERGE_EXPORTS (per series)
                                                               ├─> FEATURE_FIDELITY (reference vs test series)
                                                               └─> COMPARE_EXPORTS (optional, per series)
```

## Requirements

| Tool | Version | Notes |
|---|---|---|
| Nextflow | 25.10.4 or newer | Needs Java 17 or newer. Pin the version with `NXF_VER=25.10.4`. |
| Container engine | Apptainer, Singularity, Docker or Podman | Runs CellProfiler. |
| uv | as used for this repository | Runs the analysis steps from `uv.lock` on the host. |

CellProfiler runs in the 4.2.8 image pinned by
[nf-core/cellpainting](https://github.com/nf-core/cellpainting/tree/ba4bf6fa0a911359142f351718b93a7b9f6204ea/modules/local/cellprofiler):

| Engine | Image |
|---|---|
| Apptainer, Singularity | `https://depot.galaxyproject.org/singularity/cellprofiler:4.2.8--pyhdfd78af_0` (sha256 `116f72b2eb3e7d4ced8c5b7f452f9b84ccd6ee5728d724b760934add372c42d9`) |
| Docker, Podman | `community.wave.seqera.io/library/cellprofiler:4.2.8--aff0a99749304a7f` |

Set `--cellprofiler_container` to use another image. Apptainer images are downloaded to
`NXF_APPTAINER_CACHEDIR`; set it to shared storage, not your home directory.

The analysis steps (`MERGE_EXPORTS`, `FEATURE_FIDELITY`, `COMPARE_EXPORTS`) run in the
uv environment of this repository on the host, so the checkout must be readable from
where those tasks run. Create the environment once before launching:

```
uv sync --locked
```

Each task checks that `uv.lock` matches `pyproject.toml` (`uv lock --check`) and runs
with `uv run --no-sync`; tasks never modify the environment.

## Inputs

### Image samplesheet (`--input`)

One row per field of view. Image paths are absolute, or relative to `--image_root`.

| Column | Content |
|---|---|
| `series` | Name of the image series, for example `original` or `microsplit_<run_id>` |
| `batch`, `plate`, `well`, `site` | Identifiers of the field of view; `series`, `plate`, `well`, `site` must be unique |
| `DNA`, `ER`, `RNA`, `AGP`, `Mito` | One TIFF per channel |

Illumination functions are computed per series and plate from all fields of view of
that plate in the samplesheet, as the illumination pipeline groups by plate.

### Reference exports (`--reference_exports`, optional)

| Column | Content |
|---|---|
| `series` | Series of the samplesheet to compare |
| `export_dir` | Folder with `Image.csv` and one CSV per object from ExportToSpreadsheet |
| `illum_dir` | Optional folder with the `<plate>_Illum<channel>.npy` files of that run |

## Run

Fidelity runs when both `--reference_series` and `--test_series` are set.

```
NXF_VER=25.10.4 nextflow run main.nf \
    -profile apptainer \
    --input samplesheet.csv \
    --image_root /path/to/images \
    --reference_series original \
    --test_series microsplit_<run_id> \
    --outdir /path/to/results \
    -w /path/to/work
```

Add `-resume` to reuse finished tasks. `-stub` checks the wiring without running
CellProfiler. All parameters and their checks are in `nextflow_schema.json`.

### Test on 10 JUMP fields of view

`-profile test_orf10` runs 10 JUMP ORF fields of view (one per plate), original and
MicroSplit-predicted, and compares both series with their CellProfiler 4.2.8 GUI
exports. The image and reference paths in `conf/test_orf10.config` and
`assets/test_orf10/reference_exports.csv` are on the Human Technopole cluster storage.

```
export NXF_VER=25.10.4
export NXF_APPTAINER_CACHEDIR=/project/cell_paint_mono/containers/apptainer
uv sync --locked --project ~/Desktop/repos/CellPaintMONO
cd /project/cell_paint_mono/cellpaintmono/workflow_tests/m1_orf10
nextflow run ~/Desktop/repos/CellPaintMONO/main.nf \
    -profile test_orf10,apptainer \
    --outdir results \
    -w work
```

### On Slurm

Add the `slurm` profile to a container profile (`apptainer` or `singularity`).
Nextflow then runs as a head job and submits every task as its own Slurm job.
`scripts/hpc/nextflow_head.sbatch` is the head job launcher: it loads Java 17 and
the container engine with `module load`, puts `~/.local/bin` (Nextflow, uv) on
`PATH` and passes its arguments to `nextflow run`. Task jobs inherit this
environment. Submit it from the run folder, which keeps the Nextflow cache for
`-resume`:

```
uv sync --locked --project ~/Desktop/repos/CellPaintMONO     # once, on any machine
mkdir -p /project/cell_paint_mono/cellpaintmono/workflow_tests/<run>
cd /project/cell_paint_mono/cellpaintmono/workflow_tests/<run>
sbatch ~/Desktop/repos/CellPaintMONO/scripts/hpc/nextflow_head.sbatch \
    -profile test_orf10,apptainer,slurm --outdir results
```

The head job log is `nextflow_head_<job>.log` in the run folder. `scancel <job>`
stops Nextflow, which cancels its task jobs; submit again with `-resume` added to
continue. The defaults in `conf/slurm.config` are for the FHT HPC: partition
`cpuq` and the image caches `/project/cell_paint_mono/containers/singularity`
and `.../apptainer` (overridden by `NXF_SINGULARITY_CACHEDIR`,
`NXF_APPTAINER_CACHEDIR`). Module names can be changed with `NF_JAVA_MODULE` and
`NF_ENGINE_MODULE`. Compute nodes need the repository checkout, the uv
environment and the input paths mounted.

Use `apptainer` on this cluster. Singularity CE 3.10 unpacks the image (about
2-3 GB) into the node's `/tmp` for every task. When several tasks share a node,
`/tmp` fills up and tasks fail with `no space left on device` or a broken image
(`No module named 'encodings'`). Nextflow starts the container with a cleared
environment, so `SINGULARITY_TMPDIR` cannot be set per task. Apptainer 1.1.9
opens the image without unpacking it.

CellProfiler tasks switch off NumPy's AVX-512 code (`NPY_DISABLE_CPU_FEATURES`).
With it, NumPy orders equal values differently, which changes
`Location_MaxIntensity_*` and `RadialDistribution_*` of some objects, so results
would depend on the CPU of the node. On CPUs without AVX-512 the setting has no
effect.

## Outputs

```
<outdir>/
  cellprofiler/<series>/
    illum/                     <plate>_Illum<channel>.npy
    per_fov/<plate>_<well>_s<site>/   raw export of one task + load_data.csv + outlines/
    merged/                    Image.csv, <object>.csv, Experiment.csv, merge_report.json
  fidelity/<reference>_vs_<test>/      tables/, figures/, fidelity.yaml
  reference_comparison/<series>/       summary.json, column_differences.csv,
                                       illumination_differences.csv
  pipeline_info/               run_record.json, software_versions.yml,
                               execution trace, report and timeline
```

`merged/` combines the per-task exports of a series. `ImageNumber` is renumbered from 1
in plate, well and site order; `ObjectNumber` and `Parent_*` keep their per-image
values. The merge fails if image keys are duplicated, the tasks ran different
pipelines, an object points to a missing image or parent, or a `Count_<object>`
column disagrees with the object rows. Experiment-wide `ImageQuality_*` values in
`Experiment.csv` are removed, because each task only aggregates its own images.

`run_record.json` records the command line, profile, Nextflow version, container
engine, the container images the CellProfiler tasks ran in (for Singularity and
Apptainer with the image file in the cache folder and its SHA-256), git commit
(and whether the checkout had uncommitted changes), SHA-256 of both pipelines and
all parameters. `software_versions.yml` holds the CellProfiler version and
container image reported by each CellProfiler process and the Python, package and
`uv.lock` checksum of the analysis tasks. The trace lists the container of every
task.

## Comparison with reference exports

Images are matched on `Metadata_Plate`, `Metadata_Well`, `Metadata_Site`. Objects are
matched on `ObjectNumber` within images whose object counts agree; the largest centroid
offset of matched objects is reported to confirm the pairing. A run passes when:

- both runs hold the same images,
- every image has the same number of objects per object table,
- both runs have the same measurement columns,
- every numeric value satisfies `|test - reference| <= atol + rtol * |reference|`
  (defaults `rtol = 1e-6`, `atol = 1e-9`, set with `--compare_rtol`, `--compare_atol`),
  and text values such as metadata and image checksums are equal,
- every illumination function is within the same tolerance.

Orientation columns (`*_Orientation`) are axis angles in degrees, so their difference
is taken modulo 180: an object at -90 degrees has the same axis as one at 90 degrees.

Timings (`ExecutionTime_*`), file locations (`PathName_*`, `URL_*`), grouping
(`Group_*`), `ImageNumber` and the GUI-only `ProcessingStatus` differ between runs by
design and are not compared.

`python -m cellpaintmono.workflow.compare_exports tables` compares two folders of
result tables (for example two fidelity runs) with the same rule.

## Tests

```
uv run pytest tests/test_workflow.py
nf-test test
```

The nf-test suite runs the workflow in stub mode on the test samplesheet.
