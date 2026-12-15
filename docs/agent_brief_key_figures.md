# Brief: key_figures notebook + script cleanup (one dataset per agent)

## 1. `examples/<dataset>/key_figures.ipynb`

The user wants one short notebook per dataset with only the key figures, so they can review them
quickly and tweak how they are drawn without opening every other notebook. The other notebooks
stay as they are: do not edit or re-run them.

Key figures (the set of `microsplit_figure_reproductions/2026_10_27/figures/`, three-way, Wong palette):

| Dataset | Figures |
|---|---|
| cpg0000 | Fig 4a (both designs, `gene_subset` and `random_wells`), Fig 5b (`gene_subset`) |
| cpg0029 | Fig 4 (4A activity by dye set, 4B per compound by MoA), Fig 5 (5A, 5B), on the published feature list; plus the corrected ChromaLive + Hoechst panel |
| cpg0036 | Fig 3A (cells per well, as measured and scaled to a whole well), Fig 3B (control cell numbers) |
| cpg0039 | Fig 3B, Fig 3C, Fig 3D (published-list subsets), Fig 4E, Fig 4F |

Rules:
- Read the results the other notebooks already saved under
  `/project/cell_paint_mono/downstream_reproduction/<dataset>/three_way/`. Recompute only if a
  figure's data was never saved and the computation is quick; otherwise add a small loader.
- One section per figure, with:
  - a heading;
  - one line saying which notebook computes the data;
  - one code cell that draws it, with the settings a user would tweak (size in mm, axis ranges,
    marker size, which series to show) as plain variables at the top of that cell.
- Keep the text minimal: at most 2–3 plain sentences per figure, with the key numbers. No long
  explanations.
- Use `cellpaintmono.plotting.figure_style` (renamed from `nature_style`; same contents) and the
  existing helper module of the dataset.
- Execute with OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1. Save the notebook with
  its outputs, so the figures show when opened. Check for 0 errors and 0 unrun cells.
- Do not save images to /project. No commits.

## 2. Clean up the comments in your dataset's own scripts

The user wants clean code: remove `#` comments that are overly verbose or just restate the
code, and shorten long module and function docstrings to the essentials. Keep:
- comments that explain a non-obvious why (a quirk of the authors' code, a data fact, a bug
  workaround), shortened to one line where possible;
- the `# CellPaintMONO:` markers inside generated notebook code.

Scope: only the scripts written for this project in `examples/<dataset>/`:
- `three_way_<dataset>.py`
- `build_3way_notebooks.py`
- `profiling/*.py`
- other `.py` files you wrote

Never touch the authors' code, `original_notebooks/`, or the authors' working copies.

Behaviour must not change. Check this:
- the modules import;
- `key_figures.ipynb` runs;
- `python -m py_compile` passes on every file you cleaned.

Do not re-run the other notebooks.

## Report

Report the notebook path, the figures in it, any figure you could not make and why, and which
scripts you cleaned (lines before and after).
