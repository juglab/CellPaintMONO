# CellProfiler runs of the four experiments

Runs each experiment's own CellProfiler pipelines, in its paper's CellProfiler version, on
both series of our subset: Original (`load_data_with_illum_original.csv`) and MicroSplit
(`load_data_with_illum.csv`) in every plate folder of a prediction tree
(default `/project/cell_paint_mono/predictions/`, `--predictions` for another, e.g.
`predictions_posterior/mmse`). Same steps as the level 2 tests
(`workflow_tests/cp_versions/level2/`), scaled out with Slurm arrays.

| Experiment | CellProfiler | Image | Pipelines (sources) |
|---|---|---|---|
| cpg0000 | 4.0.6 | official | CPJUMP1 `illum_without_batchfile`, `analysis_without_batchfile_406` |
| cpg0029 | 4.2.4 | official | deposited, per batch (from the image path) |
| cpg0036 | 4.1.3 | official | `cellprofiler_pipelines/cpg0036/` (JUMP v3 reconstruction) |
| cpg0039 | 4.2.5 | + RunCellpose (`containers/`) | illum `cellprofiler_pipelines/cpg0039/`, analysis deposited per batch (AgNP: images renamed to GFP / PropidiumIodide) |

**Pipelines and channels** (since 2026-11-27): the runs use the generated copies in
`cellprofiler_pipelines/` (see its README), which keep only the channels MicroSplit unmixes
(plus cpg0029's real brightfield):

- `biological_channels/` for the original series and for uint16 predictions;
- `float32/` for float32 predictions (an ImageMath step per predicted channel divides by
  65535, as CellProfiler does when it loads uint16).

`plan.py` reads the dtype from the TIFF header of each plate folder's first predicted image
and picks the folder per unit (`dtype` column of `units.tsv`). `make_load_data.py` keeps only
the image columns in `channels.json` (`keep`) and names float32 predictions
`<name>Float32` (`float32`), the input of the ImageMath step. The first full run
(2026-11-24, uint16 MMSE tree) used the unmodified source pipelines with all channels.

Illumination functions: our own, per plate folder and series, from that folder's FOVs
(never the deposited ones). The `URL_Illum*` columns of the input files are ignored.

Check of the pipeline variants and of this runner on a few FOVs: `float32_check/`.

## Run (on hnode02)

```
cd ~/Desktop/repos/CellPaintMONO
scripts/hpc/cellprofiler_runs/submit.sh cpg0039      # likewise cpg0000, cpg0029, cpg0036
# another prediction tree, own output root, one series only:
scripts/hpc/cellprofiler_runs/submit.sh cpg0039 --root /project/cell_paint_mono/cellprofiler_runs_posterior/sample_0 \
    --predictions /project/cell_paint_mono/predictions_posterior/sample_0 --series microsplit
```

`submit.sh` writes the plan (`plan.py`) and submits three arrays, each waiting for the
previous one:

1. `illum`: one task per plate folder and series. Illum pipeline on all FOVs, then the
   analysis LoadData with the new Illum columns.
2. `analysis`: one task per chunk of FOVs (`-f first -l last` on that LoadData).
3. `merge`: one task per plate folder and series. Merges the chunks with
   `cellpaintmono.workflow.merge_exports` (join checks) and checks that every FOV is there.

Each task writes a `DONE` file and is skipped when it exists. To retry failed tasks, run
`submit.sh` again. `MAX_RUNNING` caps simultaneous analysis tasks (default 100).

## Output

`/project/cell_paint_mono/cellprofiler_runs/<experiment>/`:

- `plan/units.tsv`, `plan/chunks.tsv`: what runs where.
- `<plate folder>/<series>/illum/`: illumination functions, pipeline checksums.
- `<plate folder>/<series>/chunks/<first>-<last>/`: per-chunk exports and `analysis.log`.
- `<plate folder>/<series>/merged/`: one export per plate folder and series, input of the
  feature fidelity analysis (`scripts/fidelity/`).
- `slurm_logs/`.

Notes from the first full run (2026-11-24):

- cpg0039: the authors' analysis pipeline skips FOVs with fewer than 3 nuclei
  (FlagImage, "Skip image set if flagged"). Those FOVs keep their Image.csv row with
  empty counts and have no objects; the merge check accepts that (0 to 5 FOVs per plate,
  the same FOVs in both series).

## Feature fidelity (after all merges are done)

```
scripts/hpc/cellprofiler_runs/submit_fidelity.sh          # all groups; or give group indices
```

`fidelity_inputs.py plan` defines the fidelity groups (plate folders analysed with the
same pipeline and compared together), writes `<root>/fidelity_groups.tsv` and one config
per group to `configs/fidelity/<experiment>/<group>.yaml`. Units without `merged/DONE`
are left out with a message, so run it again once everything is merged.

| Experiment | Groups | Channels compared (the ones MicroSplit predicted) |
|---|---|---|
| cpg0000 | design x cell line (4) | DNA, ER, RNA, AGP, Mito (brightfield excluded) |
| cpg0029 | one per plate (5) | DNA, CL488R, CL488Y, CL561YE (brightfield, phase, 647 excluded) |
| cpg0036 | cell line (2) | DNA, ER, AGP, Mito |
| cpg0039 | batch (2: AgNP, DILI) | CorrGFP, CorrPI |

Then two arrays: `merge` (the group's plate exports into
`<root>/<experiment>/fidelity_inputs/<group>/{original,microsplit}/`, with
`Cells.Parent_Nuclei` added for cpg0036 and a `Metadata_control` flag where the plate
map has `Metadata_control_type`) and `fidelity` (`scripts/fidelity/run_all.py`, outputs
in `/project/cell_paint_mono/fidelity/<experiment>/<group>/`). The feature groups of the
summary table are the same for every experiment, so the summaries can be compared
(`scripts/fidelity/compare_experiments.py`, after the fidelity jobs).
