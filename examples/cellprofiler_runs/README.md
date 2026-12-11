# CellProfiler runs of the four experiments

Runs each experiment's own CellProfiler pipelines, in its paper's CellProfiler version, on
our subset, scaled out with Slurm arrays (same steps as the level 2 tests,
`workflow_tests/cp_versions/level2/`).

**Runs.** A run is one series of images of one experiment:

- `original`: the original images (`load_data_with_illum_original.csv`). Run **once** per
  experiment and shared by every prediction run.
- a prediction run (`mmse`, `sample_0` ... `sample_4`): the MicroSplit predictions of one
  prediction tree (`load_data_with_illum.csv`), by default
  `/project/cell_paint_mono/predictions_posterior/<run>`.

The original run records a checksum of every plate folder's original LoadData CSV
(`original/<experiment>/plan/original_csvs.tsv`). A prediction run is only planned when its
tree's original CSVs are byte-identical, so every prediction run is compared with exactly
the originals that were run. (All posterior trees share their originals; the older uint16
tree `predictions/` does not, for cpg0029, and would need its own originals run.)

| Experiment | CellProfiler | Image | Pipelines (sources) |
|---|---|---|---|
| cpg0000 | 4.0.6 | official | CPJUMP1 `illum_without_batchfile`, `analysis_without_batchfile_406` |
| cpg0029 | 4.2.4 | official | deposited, per batch (from the image path) |
| cpg0036 | 4.1.3 | official | `examples/cellprofiler_pipelines/cpg0036/` (JUMP v3 reconstruction) |
| cpg0039 | 4.2.5 | + RunCellpose (`containers/`) | illum `examples/cellprofiler_pipelines/cpg0039/`, analysis deposited per batch (AgNP: images renamed to GFP / PropidiumIodide) |

**Pipelines and channels** (since 2026-11-27): the runs use the generated copies in
`examples/cellprofiler_pipelines/` (see its README), which keep only the channels MicroSplit unmixes
(plus cpg0029's real brightfield):

- `biological_channels/` for the original series and for uint16 predictions;
- `float32/` for float32 predictions (an ImageMath step per predicted channel divides by
  65535, as CellProfiler does when it loads uint16).

`plan.py` reads the dtype from the TIFF header of each plate folder's first predicted image
and picks the folder per unit (`dtype` column of `units.tsv`). `make_load_data.py` keeps only
the image columns in `channels.json` (`keep`) and names float32 predictions
`<name>Float32` (`float32`), the input of the ImageMath step. The first full run
(2026-11-24, uint16 MMSE tree) used the unmodified source pipelines with all channels.

Illumination functions: our own, per plate folder and run, from that folder's FOVs
(never the deposited ones). The `URL_Illum*` columns of the input files are ignored.

Check of the pipeline variants and of this runner on a few FOVs: `float32_check/`.

## Run (on hnode02)

```
cd ~/Desktop/repos/CellPaintMONO
# once per experiment: the original images (any posterior tree has the same originals)
examples/cellprofiler_runs/submit.sh cpg0039 original --predictions /project/cell_paint_mono/predictions_posterior/mmse
# then each prediction run (tree: predictions_posterior/<run>, or --predictions TREE)
examples/cellprofiler_runs/submit.sh cpg0039 mmse
examples/cellprofiler_runs/submit.sh cpg0039 sample_0      # ... sample_4
```

Likewise cpg0000, cpg0029, cpg0036. A prediction run can be submitted as soon as the
original run is *planned* (it does not wait for its results). Replanning a run name from
another tree is refused (`plan/run.json`); use a new run name.

`submit.sh` writes the plan (`plan.py`) and submits three arrays, each waiting for the
previous one:

1. `illum`: one task per plate folder. Illum pipeline on all FOVs, then the analysis
   LoadData with the new Illum columns.
2. `analysis`: one task per chunk of FOVs (`-f first -l last` on that LoadData).
3. `merge`: one task per plate folder. Merges the chunks with
   `cellpaintmono.workflow.merge_exports` (join checks) and checks that every FOV is there.

Each task writes a `DONE` file and is skipped when it exists. To retry failed tasks, run
`submit.sh` again. `MAX_RUNNING` caps simultaneous analysis tasks (default 100).

## Output

`/project/cell_paint_mono/cellprofiler_runs/<run>/<experiment>/` (`--runs_root` for another
root):

- `plan/units.tsv`, `plan/chunks.tsv`: what runs where; `plan/run.json`: the prediction
  tree; `plan/original_csvs.tsv` (original run only): checksums of the original CSVs.
- `<plate folder>/illum/`: illumination functions, pipeline checksums.
- `<plate folder>/chunks/<first>-<last>/`: per-chunk exports and `analysis.log`.
- `<plate folder>/merged/`: one export per plate folder, input of the feature fidelity
  analysis (`scripts/fidelity/`).
- `slurm_logs/`.

The first full run (2026-11-24, uint16 MMSE tree, unmodified pipelines, the older layout
with both series in one root) is in `/project/cell_paint_mono/cellprofiler_runs_old_pipelines/`.

Notes from the first full run (2026-11-24):

- cpg0039: the authors' analysis pipeline skips FOVs with fewer than 3 nuclei
  (FlagImage, "Skip image set if flagged"). Those FOVs keep their Image.csv row with
  empty counts and have no objects; the merge check accepts that (0 to 5 FOVs per plate,
  the same FOVs in both series).

## Feature fidelity: dataset comparison (original vs one prediction run)

After the merges of the original run and of the prediction run:

```
examples/cellprofiler_runs/submit_fidelity.sh mmse          # all groups; or give group indices
examples/cellprofiler_runs/submit_fidelity.sh sample_0      # ...
```

`fidelity_inputs.py plan <run>` defines the fidelity groups (plate folders analysed with the
same pipeline and compared together), pairing the plate folders of `original` and `<run>`. A
group is planned only when all its plate folders are merged in both runs (the others are
listed), so run it again once everything is merged. It writes
`<runs_root>/<run>/fidelity/groups.tsv` and one config per group in
`<runs_root>/<run>/fidelity/configs/<experiment>/<group>.yaml`.

| Experiment | Groups | Channels compared (the ones MicroSplit predicted) |
|---|---|---|
| cpg0000 | design x cell line (4) | DNA, ER, RNA, AGP, Mito (brightfield excluded) |
| cpg0029 | one per plate (5) | per batch: DNA, ER, RNA, AGP, Mito (Batch1, 3); + GP, Actin instead of AGP (Batch2); DNA, CL488R, CL488Y, CL561YE (Batch5). Brightfield, phase, 647 excluded |
| cpg0036 | cell line (2) | DNA, ER, AGP, Mito |
| cpg0039 | batch (2: AgNP, DILI) | CorrGFP, CorrPI |

Then, per run:

1. `merge` (one array task per group): the group's plate exports into
   `<runs_root>/<run>/<experiment>/fidelity_inputs/<group>/` and, once for all prediction
   runs, `<runs_root>/original/<experiment>/fidelity_inputs/<group>/`, with
   `Cells.Parent_Nuclei` and plate folder names as `Metadata_Plate` added for cpg0036 and a
   `Metadata_control` flag where the plate map has `Metadata_control_type`. The shared
   original inputs are protected by a file lock (two runs' merges can run at the same
   time) and their `DONE` lists the plate folders; a reuse with other folders is refused.
2. `yardstick` (per group, an array of 20 parts; 2 for a `--test` run): the well-to-well
   yardstick from the original cells only, 1000 random well pairs per group (decided
   2026-12-01: the same number for every group, so every yardstick is equally precise).
   It is the same for every prediction run, so it is computed once, in
   `/project/cell_paint_mono/fidelity/dataset/yardstick/<experiment>/<group>/`. A group
   whose yardstick is done, or queued by another run's submission (`SUBMITTED`), is not
   submitted again; that run's fidelity job waits for the queued one.
3. `fidelity` (one job per group, after its merge and yardstick):
   `scripts/fidelity/run_all.py`, outputs in
   `/project/cell_paint_mono/fidelity/dataset/<run>/<experiment>/<group>/` (tables, figures,
   and `raw/` with every distance and shuffle result; see `scripts/fidelity/README.md`).
   A group whose outputs are `DONE` is skipped.

Jobs whose dependency failed are cancelled, so running `submit_fidelity.sh` again resubmits
only what is missing. To redraw figures (or add new ones) from the saved results, without
recomputing: `python scripts/fidelity/run_all.py --config <group config> --figures_only`.

The feature groups of the summary table are the same for every experiment, so the
summaries can be compared: `examples/compare_experiments.py --run <run>` (after the
fidelity jobs; outputs in `fidelity/dataset/<run>/comparison/`).

Comparing the posterior runs of a dataset with each other (mmse vs sample_0 ... sample_4,
`fidelity/posterior/`) is not implemented yet.

Layout check of these scripts on the first run's outputs (symlinked into the new layout,
concurrent merges of two runs sharing the originals):
`/project/cell_paint_mono/cellpaintmono/workflow_tests/run_layout_check/`.
