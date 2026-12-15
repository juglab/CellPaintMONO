# Brief for the per-dataset agents: three-way notebooks (Phase C, second part)

You build the **three-way versions** of the authors' figure notebooks for **one dataset** (named
in your task). Every figure the subsets support is redrawn with three series side by side:

| Series | Data |
|---|---|
| Original (full) | exactly the published profiles/results (decision D1) |
| Original (subset) | our CellProfiler run on the raw subset images, profiled by our PROFILING step |
| MicroSplit (subset) | our CellProfiler run on the MicroSplit mmse predictions, same profiling |

The profiling is **done and checked**; your inputs are ready (paths in your task). Do not re-run
or change profiling.

## Read first
1. `docs/downstream_reproduction_plan.md`: sections on your dataset, decisions D1–D7, and the
   findings list near the end (many are about your dataset).
2. Your dataset's `examples/<dataset>/NOTEBOOK_INVENTORY.md`, `DATA.md`, `REPRODUCTION_CHECK.md`
   (written in the first part; the A3 working copies there already run on the published data).
3. **The finished model to copy:** cpg0029. `examples/cpg0029/three_way_cpg0029.py` (shared
   helpers: input preparation, feature-selection comparison tables, cell counts, seed spread,
   figures) and `examples/cpg0029/build_3way_notebooks.py` (writes the `*_3way.ipynb` notebooks
   from cell lists). Follow the same pattern: a `three_way_<dataset>.py` helper module + a
   `build_3way_notebooks.py` that writes the notebooks, then execute them.
4. `/project/cell_paint_mono/claude/AGENTS.md` (rules for the data folders).

## What each three-way notebook must have
- The authors' analysis code **unchanged** (only paths, plus the loop over three series). Never fix
  or improve their method. Any unavoidable change: `# CellPaintMONO:` comment with the reason.
- **Feature selection comparison** first (decision D2 / task B9): features kept per series, how
  many are shared between each pair, exact names, and which rule removed each feature (from the
  pipeline's `*_dropped.csv` files where they exist, else recompute with the authors' function).
- **Cell counts** in two versions (D3): as measured, and scaled to the whole well (fields in the
  full data / fields imaged in the subset; your DATA.md has the numbers).
- **UMAPs** (D4): fitted on Original (full), subsets projected onto that fit (`.transform`).
- **Randomness:** set one fixed seed before each random step, the same for all three series, and
  report the spread over seeds 0–9 next to each affected number (cpg0029 `seed_spread`).
- **Compare like with like:** where the full data cover more plates/wells/compounds than the
  subsets, also give the full-data number restricted to the subset's plates/wells/compounds, and say
  so in a markdown cell.
- A short plain-language markdown cell under each figure: what it shows and the key numbers for
  the three series. Plain words, real numbers, no jargon (the user asks for this).

## Figure style
`~/Desktop/repos/microsplit_figure_reproductions/2026_10_27/scripts/figure_style.py`
(import as `ns`). Colours: Original (full) green rgb(0,158,115), Original (subset) orange
rgb(230,159,0), MicroSplit (subset) blue rgb(0,114,178). plotly, 7 pt Arial, ≤180 mm wide.
Figures stay **inline** in the executed notebooks. **Do not save images to `/project`.** For a
quick visual check of your own, export PNGs to your scratch space only; kaleido is missing in some
envs: the `cpm-cpg0036` env has plotly 5.13.1 + kaleido 0.2.1 and can render figure JSON. Check
your figures by eye (overlaps, legends, titles cut off) and fix the layout before finishing.

## Environments
Use the dataset's env and kernel: `cpm-cpg0000`, `cpm-cpg0029`, `cpm-cpg0036`, `cpm-cpg0039`
(run with `PYTHONNOUSERSITE=1`). Execute notebooks with `jupyter nbconvert --to notebook --execute
--inplace` (or papermill) in that env; outputs saved in the notebook. Logs and derived tables go in
`/project/cell_paint_mono/downstream_reproduction/<dataset>/three_way/`.

## Hard rules
- Write only in `examples/<dataset>/` and `/project/cell_paint_mono/downstream_reproduction/<dataset>/three_way/`
  (+ your scratch space). Read-only: `/project/cell_paint_mono/claude/` and symlink targets, the
  authors' clones, the published data, `bin/`, `configs/`, `conf/`, `modules/`, `subworkflows/`,
  `main.nf`, `cellpaintmono/`, other datasets' folders. If shared code needs a change, report it.
- No git commits. No new conda envs (report if one is needed). No Slurm.
- If two sources disagree, write it down; do not silently pick one.
- If something would take more than ~1 hour to run, stop and report.

## Report back (final message)
Short and plain: which notebooks you built and ran (all executed without errors?), the key numbers
per figure for the three series, anything that differs from the paper or looks odd, every
decision you had to make, anything unresolved. List every file you created or changed.
