# Brief for the per-dataset agents (Phase C, first part)

You work on **one dataset** (named in your task). Read first, in this order:
1. `docs/downstream_reproduction_plan.md` (the whole plan; sections 3, 4, 6, 7, 8 and 9 matter most).
2. `/project/cell_paint_mono/claude/AGENTS.md`, then `claude/project_metadata.md`, `claude/glossary.md`,
   and `claude/<your dataset>/metadata.md` plus the metadata.md files of the folders you use.
3. The paper text: `/tmp/claude-14620/s/020219354875/scratchpad/papers/` (pdftotext copies) or
   `/home/diya.srivastava/Desktop/repos/cellpaintmono-hub/papers/<dataset>.md`.

## Hard rules
- `/project/cell_paint_mono/claude/` and everything its symlinks point to are **read-only**.
  The authors' clones in `/project/cell_paint_mono/<repo>/` are read-only too.
- Write only in: `examples/<dataset>/` (this repo), `/project/cell_paint_mono/downstream_reproduction/<dataset>/`
  (derived data, logs), downloads for your dataset where the plan says, and your scratch space.
- Do not touch `cellpaintmono/`, `modules/`, `conf/`, `configs/`, `nextflow*`, other datasets' folders.
  The main session builds the shared code (Phase B) in parallel.
- No git commits, no pushes. No new conda env named like an existing one; new envs are named
  `cpm-<dataset>` (one per dataset; if two pycytominer versions are needed, `cpm-<dataset>-<version>`).
- **The authors' analysis must stay exactly theirs.** Never "fix" or "improve" their code.
  If something fails (missing file, version), record it and the smallest change made, with the reason.
- If two sources disagree (paper vs code vs published file), write it down; do not silently pick one.
- Excluded FOVs: `data_for_unmixing/<set>/excluded_fovs.csv` must stay excluded.
- Do not save figure images to `/project`; figures stay inline in notebooks (user reviews them first).
- Heavy jobs: no Slurm on the login node (`sbatch` is not on PATH); keep runs reasonable, and if
  something would take more than ~1 hour, stop and report instead.

## Your tasks now (they do not need Phase B)
1. **C0 inventory** → `examples/<dataset>/NOTEBOOK_INVENTORY.md`: every analysis notebook/script
   in the authors' repo(s) for this dataset: which paper figure/table it makes, what it reads, and
   its category: (a) runs on our subsets, (b) runs but subset too small to mean much, (c) needs data
   the subsets do not have. Include profiling notebooks (they are the A2 reference).
2. **C0b pristine copies** → `examples/<dataset>/original_notebooks/` (byte-identical copies, keep
   sub-folders and helper modules like `utils.py` they import) + `SOURCE.md` (repo URL, commit, licence,
   date copied; for `fefossa/livecellpainting`: no licence file, copied with the authors' permission
   obtained by the user).
3. **A1 / A4 for your dataset**: any downloads the plan lists for your dataset; one environment
   matching the authors' versions as closely as possible (start from the existing env if one fits;
   list in `examples/<dataset>/environment.yml`, with exact versions from `conda list`). Note any
   version the authors pinned that cannot be installed.
4. **A3 reproduction on Original (full)**: for every (a), (b) and (c) analysis notebook, make a
   working copy `examples/<dataset>/<same name>.ipynb` whose only changes are data paths (point to
   the published data on `/project`) and, if unavoidable, version fixes (each change marked with a
   `# CellPaintMONO:` comment). Run it on the **published** data and compare against the
   published numbers (source-data files, result CSVs, paper text values). Write
   `examples/<dataset>/REPRODUCTION_CHECK.md`: per figure/number, published value vs ours,
   PASS / DIFF (with the size of the difference and the cause if found).
   Do NOT yet add the two subset series or restyle figures: that comes after Phase B.
5. **Data map** → `examples/<dataset>/DATA.md`: exact paths of (i) the published profiles used as
   Original (full), (ii) our Original (subset) CellProfiler outputs and (iii) our MicroSplit `mmse`
   CellProfiler outputs for the subset (use `claude/catalog.csv`), with plates/wells/fields covered
   and fields per well imaged vs in the full data. Also any published per-cell data (SQLite / .db)
   for the A2 profiling check.

## Report back (final message)
Plain language, short. What was done, what passed, what differs and why, anything unresolved,
anything you had to decide. List every file you created.
