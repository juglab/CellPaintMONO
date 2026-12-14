# CellPaintMONO

CellPaintMONO measures how well Cell Painting features survive computational
multiplexing with [MicroSplit](https://www.biorxiv.org/content/10.1101/2025.02.10.637323v3.abstract).
It runs the same CellProfiler pipeline on the original multi-channel images and on
MicroSplit predictions of those channels, then compares the two feature sets at the
level of single cells, image-level distributions, and well-level profiles.

The repository contains:

- a Nextflow workflow that runs CellProfiler headlessly and the fidelity analysis;
- the `cellpaintmono` Python package, which implements the comparison;
- the CellProfiler pipelines used for each public dataset;
- scripts for MicroSplit prediction and for running large jobs on a Slurm cluster.

## Pipeline overview

![CellPaintMONO pipeline](docs/images/metro_map.svg)

1. **Image acquisition.** Original Cell Painting images, one TIFF per channel and field
   of view, from the [Cell Painting Gallery](https://cellpainting-gallery.s3.amazonaws.com/index.html).
2. **MicroSplit prediction.** The normalised channels are averaged into a single image, and
   MicroSplit unmixes that image back into the individual channels
   (`scripts/run_microsplit_combine.py`, `scripts/run_microsplit_predict.py`). This step
   runs outside the Nextflow workflow, in its own environment.
3. **CellProfiler feature extraction.** Illumination correction is computed per plate,
   segmentation and measurement run per field of view, and the per-field exports are
   merged and checked per image series.
4. **Feature fidelity.** The MicroSplit series (test) is compared with the original
   series (reference). Every distance is reported against a shuffle noise floor and
   the difference between two wells of the reference data.
5. **Posterior uncertainty.** Besides its best single guess (mmse), MicroSplit can draw
   several possible unmixed images per field (posterior samples). Each sample goes
   through steps 3 and 4 like the mmse prediction. This step follows each original cell
   into the mmse and sample runs, through the cell matches of step 4, and asks for every
   feature how far the predictions are from the original, how much the samples disagree,
   and whether they disagree where the prediction is wrong
   (`cellpaintmono.fidelity.posterior`). Like step 2, it runs outside the Nextflow
   workflow; our runs are in [examples/](examples/README.md).
6. **Reference comparison (optional).** The headless exports are compared with existing
   exports of the same images, for example from the CellProfiler GUI, to confirm that
   the workflow reproduces them.
7. **Profiling.** The merged CellProfiler exports of the original and MicroSplit series
   are collected per plate into SQLite, averaged per well, annotated with the plate map,
   normalised and reduced by feature selection with
   [pycytominer](https://github.com/cytomining/pycytominer). Each paper runs with its
   own pycytominer version and settings (`configs/profiling/`, `containers/`).
8. **Experiment notebooks.** The authors' notebooks for each paper run on the profiles
   of the original and MicroSplit series. *Reproducibility*: each figure is redrawn from
   the published profiles of the full plates, from the original images of our subset and
   from the MicroSplit prediction of the same subset. *Comparison analysis*: the
   conclusions of the paper are compared between the original and MicroSplit series.
   Like steps 2 and 5, this runs outside the Nextflow workflow; the notebooks are in
   [examples/](examples/README.md).

The schematic follows the nf-core
[workflow schematic guidelines](https://nf-co.re/docs/community/brand/workflow-schematics).
It is rendered with [nf-metro](https://github.com/seqeralabs/nf-metro) from
`assets/metro_map.mmd`:

```bash
uvx --from 'nf-metro[font]>=3.0.0' nf-metro render assets/metro_map.mmd --embed-font --no-dark-mode-css -o docs/images/metro_map.svg
```

## Background

**Cell Painting** is a morphological profiling assay. Cells are plated in multi-well
plates, treated with perturbations, stained with up to six fluorescent dyes for
different organelles, and imaged in five channels on a high-throughput microscope.
Image analysis software such as [CellProfiler](https://cellprofiler.org/) then
segments the cells and extracts thousands of morphological features per cell, which
are aggregated into profiles of each perturbation
([Bray et al., 2016](https://www.nature.com/articles/nprot.2016.105);
[Cimini et al., 2023](https://www.nature.com/articles/s41596-023-00840-9)).

**MicroSplit** is a deep-learning method that unmixes several fluorescent structures
imaged in a single channel into separate, denoised channels. Applied to Cell Painting,
it could reduce the number of channels to acquire, and with it imaging time, light
exposure, and storage. MicroSplit is implemented in
[CAREamics](https://careamics.github.io/).

CellPaintMONO asks whether features extracted from MicroSplit predictions can stand in
for features from the original images in downstream profiling.

## Installation

The analysis environment is managed with [uv](https://docs.astral.sh/uv/) and requires
Python 3.10 to 3.12.

```bash
git clone https://github.com/juglab/CellPaintMONO.git
cd CellPaintMONO
uv sync --locked
```

MicroSplit prediction requires NumPy < 2 and PyTorch, and runs in a separate conda
environment:

```bash
conda env create -f microsplit_env.yml
```

The Nextflow workflow additionally requires Nextflow 25.10.4 or newer (Java 17 or newer)
and a container engine (Apptainer, Singularity, Docker or Podman) to run CellProfiler.

## Usage

### Nextflow workflow

The workflow takes a samplesheet with one row per field of view and one TIFF per
channel. Fidelity runs when both a reference and a test series are given.

```bash
NXF_VER=25.10.4 nextflow run main.nf \
    -profile apptainer \
    --input samplesheet.csv \
    --image_root /path/to/images \
    --reference_series original \
    --test_series microsplit_<run_id> \
    --outdir results
```

Add the `slurm` profile to submit each task as a Slurm job. The full description of
inputs, outputs, profiles, provenance records and the reference comparison is in
[docs/workflow.md](docs/workflow.md). All parameters are listed in `nextflow_schema.json`.

### Fidelity analysis on existing exports

The fidelity analysis can also run directly on two folders of CellProfiler
ExportToSpreadsheet output:

```bash
uv run python scripts/fidelity/run_all.py --config configs/fidelity/example.yaml
```

The steps, outputs and methods are described in
[scripts/fidelity/README.md](scripts/fidelity/README.md).

### Per-dataset CellProfiler runs

Each dataset was published with its own CellProfiler pipelines and version.
`examples/cellprofiler_runs/` runs these pipelines on the original and predicted
images with Slurm arrays; see its [README](examples/cellprofiler_runs/README.md).
The notebooks analysing these runs are in [examples/](examples/README.md).

## Datasets

| Dataset | Description | CellProfiler |
|---|---|---|
| [cpg0000-jump-pilot](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1) | JUMP pilot: chemical, ORF and CRISPR perturbations in U2OS and A549 cells | 4.0.6 |
| [cpg0029-chroma-pilot](https://www.sciencedirect.com/science/article/pii/S2472555225000619) | Cell Painting and live-cell ChromaLive staining across several batches | 4.2.4 |
| [cpg0036-EU-OS-bioactives](https://www.sciencedirect.com/science/article/pii/S2589004225007060) | EU-OPENSCREEN bioactive compounds in HepG2 and U2OS cells | 4.1.3 |
| [cpg0039-garcia-fossa-livecellpainting](https://www.molbiolcell.org/doi/10.1091/mbc.E24-07-0308) | Live Cell Painting with acridine orange (DILI and AgNP viability batches) | 4.2.5 |

All datasets are available from the Cell Painting Gallery
([Weisbart et al., 2024](https://www.nature.com/articles/s41592-024-02399-z)). The
pipelines, and the channels kept for each dataset, are described in
[examples/cellprofiler_pipelines/README.md](examples/cellprofiler_pipelines/README.md).

## Repository structure

```
main.nf, nextflow.config     Nextflow workflow
modules/local/               Workflow processes (CellProfiler, merge, fidelity, comparison)
conf/, assets/               Workflow profiles, samplesheet schemas, test data, schematic source
cellpaintmono/
  fidelity/                  Feature fidelity analysis
  workflow/                  Export merging and comparison used by the workflow
  microsplit/                Interface to the MicroSplit scripts
cellprofiler_pipelines/      Default CellProfiler pipelines of the workflow
configs/                     Example configuration for the fidelity analysis
containers/                  CellProfiler + RunCellpose container definition
scripts/                     MicroSplit, fidelity and Slurm scripts
examples/                    Pipelines, runs, analyses and notebooks of our four datasets
docs/                        Workflow documentation and schematic
tests/                       pytest and nf-test suites
```

## Testing

```bash
uv run pytest
nf-test test
```

The nf-test suite runs the workflow in stub mode on a small samplesheet, without
CellProfiler.

## Citation

If you use this repository, please cite MicroSplit:

> MicroSplit: Semantic unmixing of fluorescent microscopy data.
> bioRxiv (2025). doi: [10.1101/2025.02.10.637323](https://doi.org/10.1101/2025.02.10.637323)

The CellPaintMONO pipelines are adapted from the pipelines published with each
dataset, in particular the
[CPJUMP1 pipelines](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/tree/56845c7d4dc322652952783d91dae0ffef47829f/pipelines/2020_11_04_CPJUMP1).
The CellProfiler container is the one pinned by
[nf-core/cellpainting](https://github.com/nf-core/cellpainting).

## License

BSD 3-Clause. See [LICENSE](LICENSE).
