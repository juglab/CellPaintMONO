# cpg0039 (Live Cell Painting, acridine orange) illumination pipeline

The authors did not deposit an illumination pipeline. They state that their illumination
functions were made with the JUMP pipeline `JUMP_illum_LoadData_v1.cppipe`
(`broadinstitute/imaging-platform-pipelines`, `JUMP_production`; personal communication,
2026-11-23). `cpg0039_illum.cppipe` is that pipeline (@ `7b107db`) reduced to the two
acridine orange channels. The analysis pipelines are the deposited ones
(`cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/pipelines/<batch>/analysis.cppipe`).
Run with CellProfiler **4.2.5**.

Input: `load_data.csv` with `AOGFP` (AO green) and `AOPI` (AO red) images and
`Metadata_Plate`. Output: `<Plate>_IllumAOGFP.npy`, `<Plate>_IllumAOPI.npy`, the names the
DILI analysis pipeline expects. The AgNPViability pipeline names the same images `GFP`,
`PropidiumIodide`, `IllumGFP`, `IllumPI`; rename the LoadData columns for those plates.

## Changes to JUMP_illum_LoadData_v1

| Module (JUMP number) | Setting | JUMP | cpg0039 | Why |
|---|---|---|---|---|
| Resize, CorrectIlluminationCalculate, Resize, SaveImages for RNA, AGP, Mito and 3 brightfield (8 to 25, 26, 29 to 33) | | present | removed | two channels |
| DNA modules (2 to 4, 27) | image names | `OrigDNA`, `IllumDNA`, ... | `AOGFP`, `IllumAOGFP`, ... | AO green takes the DNA slot |
| ER modules (5 to 7, 28) | image names | `OrigER`, `IllumER`, ... | `AOPI`, `IllumAOPI`, ... | AO red takes the ER slot |
| Upsampling Resize (4, 7) | method | by factor 5 | to the size of the input image (`AOGFP`, `AOPI`) | 0.2 then ×5 turns 904×1224 into 905×1225; the deposited functions are 904×1224. Downsampling (0.2) and the median filter (20 px) are unchanged |

Checked: loads in the official 4.2.5 image (2026-11-23). Not yet run on images.
