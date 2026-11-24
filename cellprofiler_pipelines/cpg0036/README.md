# cpg0036 (EU-OS bioactives) CellProfiler pipelines: a reconstruction

The authors of cpg0036 (Wolff et al., iScience 28, 112445, 2025) did not publish their
CellProfiler pipelines. They state that they used CellProfiler 4.1.3 with the JUMP analysis
pipeline v3, adjusted to their four channels (STAR Methods, "Image feature extraction").
These two pipelines are a **reconstruction**: the unmodified JUMP v3 pipelines with exactly
the changes the paper describes, checked against the authors' published profiles.

| File | Base | Purpose |
|---|---|---|
| `cpg0036_illum.cppipe` | `JUMP_illum_LoadData_v1.cppipe` | one illumination function per plate and channel, `<Plate>_Illum{DNA,ER,AGP,Mito}.npy` |
| `cpg0036_analysis.cppipe` | `JUMP_analysis_v3.cppipe` | segmentation and single-cell features |

Base: `broadinstitute/imaging-platform-pipelines` @ `7b107db5b54cbe3f0cce4e6488dc24e374d235a0`,
`JUMP_production/` (DateRevision 413). Run with CellProfiler **4.1.3**
(`cellprofiler/cellprofiler:4.1.3`).

## Inputs

Channel names as in the authors' deposited `load_data.csv`: `OrigDNA` (Hoechst 33342),
`OrigER` (Concanavalin A + SYTO 14), `OrigAGP` (WGA + phalloidin), `OrigMito`
(MitoTracker). The analysis pipeline also needs `IllumDNA`, `IllumER`, `IllumAGP`,
`IllumMito` columns (`load_data_with_illum.csv`). The illumination pipeline groups by
`Metadata_Plate`; the analysis pipeline by plate, well and site.

## Changes to JUMP v3

Module numbers are those of the JUMP v3 files.

| # | Pipeline | Module | Setting | JUMP v3 | cpg0036 | Source |
|---|---|---|---|---|---|---|
| 1 | illum | Resize, CorrectIlluminationCalculate, Resize (8 to 10, 17 to 25), SaveImages (30 to 33) | channels | DNA, ER, RNA, AGP, Mito, 3 brightfield | DNA, ER, AGP, Mito (16 modules removed) | "four-channel dataset (DNA, ER, AGP and Mito)" |
| 2 | analysis | CorrectIlluminationApply (2) | image groups | 8 | DNA, ER, AGP, Mito | same |
| 3 | analysis | MeasureImageQuality (3) | images | 8 `Orig*` | `OrigAGP, OrigDNA, OrigER, OrigMito` | same |
| 4 | analysis | MeasureImageQuality (4) | images | `OrigDNA`, `OrigRNA` | `OrigDNA` | same |
| 5 | analysis | MeasureColocalization, MeasureGranularity, MeasureObjectIntensity, MeasureObjectIntensityDistribution, MeasureTexture (12, 13, 14, 18, 20) | images | 8 | `AGP, DNA, ER, Mito` | same |
| 6 | analysis | MaskImage (29, 30, 31, 33) | | BFHigh, BFLow, Brightfield, RNA | removed | same |
| 7 | analysis | MeasureImageIntensity (34) | images | 8 + background-only | 4 + background-only | same |
| 8 | analysis | IdentifySecondaryObjects (9) | input image | `RNA` | `ER` | "Cells were segmented based on the ER channel" |
| 9 | analysis | IdentifySecondaryObjects (9) | threshold bounds | `0.005,.06` | `0.005,0.6` | "fixed to 0.005 and 0.6" |
| 10 | analysis | MeasureColocalization (12) | Costes auto threshold | No | Yes (method Faster, unchanged) | "The Faster method was used to compute a Costes thresholding"; Costes features are in the published profiles |
| 11 | analysis | OverlayOutlines, SaveImages (35 to 38) | enabled | Yes | No | our choice: outline images do not affect features; re-enable if needed |
| 12 | analysis | ExportToSpreadsheet (39) | measurements | 7,883 | 4,055: removed channels dropped, 36 Costes added, `ExecutionTime_<n>` renumbered | follows 1 to 11 |

Everything else is JUMP v3 as published and matches the paper's description (illumination
median filter 20 px, rescaled, across all images, applied by division; nuclei and cell
segmentation settings; all measurement settings). JUMP's background subtraction of the DNA
image before nuclei segmentation (modules 6 and 7) is kept; the paper does not mention it.
The paper's texture sentence lists only DNA, ER and Mito, but the published profiles contain
AGP texture, so AGP texture is kept.

## Checks (2026-11-23)

- Both pipelines load in the official 4.1.3 image; all module settings are valid apart from
  image names that need a `load_data.csv` to resolve.
- The exported Cells, Cytoplasm and Nuclei features, excluding Location, Number, Parent and
  Children columns, are exactly the 2,977 features of the published per-well profiles
  (Zenodo 10.5281/zenodo.13309566; 1,035 Cells, 1,021 Cytoplasm, 921 Nuclei). The authors'
  profiles name the objects `Nuc` and `Cyto`; here they keep the JUMP names `Nuclei` and
  `Cytoplasm`.
- Not yet run on images.
