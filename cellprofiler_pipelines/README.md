# CellProfiler pipelines

| Folder | What |
|---|---|
| `cpg0036/`, `cpg0039/` | Pipelines we reconstructed or adapted (see their READMEs). The other published pipelines are used from `/project/cell_paint_mono/` (paths in `make_variants.py` and `scripts/hpc/cellprofiler_runs/plan.py`). |
| `biological_channels/<experiment>/` | Every pipeline the runs use, restricted to the channels MicroSplit unmixes (cpg0029 also keeps its real brightfield). For the **original images** and for **predictions saved as uint16**. |
| `float32/<experiment>/` | The same pipelines plus an ImageMath rescaling step. For **predictions saved as float32**. |
| `channels.json` | Per pipeline: source file, predicted channels (rescaled in `float32/`), raw channels, dropped channels. |
| `1_illumination_correction.cppipe`, `2_main_analysis.cppipe` | Default pipelines of the Nextflow workflow (`nextflow.config`); not used by the Slurm runs in `scripts/hpc/cellprofiler_runs/`. |

`biological_channels/` and `float32/` are generated: do not edit them by hand. Change the
source pipeline or `make_variants.py`, then run

    python3 cellprofiler_pipelines/make_variants.py          # rewrite both folders
    python3 cellprofiler_pipelines/make_variants.py --check  # fail if they are out of date

The script prints every module it disables or edits.

## biological_channels: only the unmixed channels

MicroSplit unmixes the fluorescent stain channels from one input image. Channels it does not
predict (brightfield, digital phase contrast, and stains a batch did not unmix) are dropped
from the pipelines, so the original and predicted series measure exactly the same channels.
**Exception: cpg0029 keeps its real brightfield images** (a raw channel, the same file in
both series), because brightfield features are in the authors' published profiles behind
Figs 4 and 5 (hub DECISIONS 2026-11-18 and 2026-11-27).

| Experiment | Pipeline | Predicted (rescaled in `float32/`) | Raw (kept) | Dropped |
|---|---|---|---|---|
| cpg0000 | illum, analysis | DNA, RNA, ER, AGP, Mito | | Brightfield, HighZBF, LowZBF |
| cpg0029 | 2023_05_15_Batch1 (standard_cp, mitobrilliant) | DNA, RNA, ER, AGP, Mito | Brightfield | Phase, Actin |
| cpg0029 | 2023_05_17_Batch2 (phalloidin_400ls) | DNA, RNA, ER, GP, Mito, Actin | Brightfield | Phase |
| cpg0029 | 2023_05_17_Batch3 (post_chromalive_cp) | DNA, RNA, ER, AGP, Mito | Brightfield | Phase, Actin |
| cpg0029 | 2023_08_02_Batch5 (chromalive) | DNA, CL488R, CL488Y, CL561YE | Brightfield | Phase, 647 |
| cpg0036 | illum, analysis | DNA, ER, AGP, Mito | | none (identical to `cpg0036/`) |
| cpg0039 | illum, DILI and AgNPViability analysis | AOGFP, AOPI (GFP, PropidiumIodide in AgNPViability) | | none (identical to the sources) |

cpg0029 channel identities are from the Phenix `Index.idx.xml` of each plate: Phase =
"Digital Phase Contrast", Brightfield = "Brightfield high", Actin in Batch1/3 = "PhenoVue
400LS" (no 400LS dye on those plates; features dropped by the authors) and 647 = "Alexa 647"
(absent from the published profile).

A dropped channel is followed through the pipeline: modules that only process it (its
Resize, CorrectIlluminationCalculate and SaveImages chain in the illum pipelines, cpg0000's
ImageMath copies) are **disabled**, and it is **removed** from modules that handle several
channels (CorrectIlluminationApply groups, the image lists of MeasureImageQuality,
MeasureColocalization, MeasureGranularity, MeasureObjectIntensity,
MeasureObjectIntensityDistribution, MeasureTexture, MeasureImageIntensity). Segmentation
never uses a dropped channel, so nuclei and cells are unchanged. The LoadData CSV must not
contain the dropped channels either (LoadData loads every image column it is given).

## float32: rescaling float32 predictions

With `Rescale intensities?: Yes` (all pipelines), CellProfiler divides a **uint16** image by
65535 when loading it, so intensities are in [0, 1]. A **float32** image is loaded
unchanged. MicroSplit posterior predictions are float32 on the raw intensity scale (for
example 368 to 23139), so without rescaling they would be about 65535 times brighter than
the original images.

`float32/` pipelines insert one ImageMath module per predicted channel right after LoadData
(raw channels such as cpg0029's brightfield are uint16 and are not touched):

    <name>Float32  x (1/65535)  ->  <name>      values < 0 set to 0, > 1 set to 1

so every downstream module and every feature name is the same as in `biological_channels/`.
The clipping matches the uint16 path, which can never leave [0, 1]. The LoadData CSV must
name the predicted images `<name>Float32` (`FileName_OrigDNAFloat32`,
`PathName_OrigDNAFloat32`, ...; the names are in `channels.json`). Consequences:

- Image.csv records the loader columns (`FileName_`, `PathName_`, `URL_`, `MD5Digest_`,
  `Scaling_`, `Height_`, `Width_`) under `<name>Float32`, and `ExecutionTime_` /
  `ModuleError_` module numbers are shifted. These are metadata, excluded from the features.
- cpg0036's ExportToSpreadsheet exports a fixed column list; its entries are renamed and
  renumbered to match.

Checked on 2 FOVs per experiment and cpg0029 batch through the real runner (A original
uint16 + `biological_channels/` vs B float32 copy of the same pixels + `float32/` vs C mmse
predictions): `scripts/hpc/cellprofiler_runs/float32_check/`, results and figures in
`/project/cell_paint_mono/cellpaintmono/workflow_tests/float32_pipeline_check/`.

Do **not** use `float32/` for uint16 images: they would be divided by 65535 twice.
