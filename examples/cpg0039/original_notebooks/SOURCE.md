# Source of the files in `original_notebooks/`

Byte-identical copies of the authors' files (Garcia-Fossa et al., *Mol. Biol. Cell* 36:mr7, 2025,
"Live-cell painting: image-based profiling in live cells using acridine orange"). Nothing here is
edited. Working copies with our path changes are one folder up (`examples/cpg0039/*.ipynb`).

Copied on 2026-12-13 with `git archive HEAD` (or `git show <commit>:<path>`) from the clones on
`/project/cell_paint_mono/`, so local edits in those clones (e.g. the added `hdbscan` line in
`livecellpainting/environment.yml`) are **not** in these copies.

| Folder | Upstream repository | Commit | Commit date | Licence |
|---|---|---|---|---|
| `livecellpainting/` | https://github.com/fefossa/livecellpainting | f0575bfcf9caed16734eb6c55e2bc7555afe89db | 2025-02-16 | **No licence file.** Copied with the authors' permission, obtained by the user (Diya Srivastava), who is telling the authors where the copies are kept. |
| `scripts_notebooks_fossa/` | https://github.com/broadinstitute/scripts_notebooks_fossa | ed1ae52907260d899edbb2fd00f4d4aa812ebb8a | 2024-03-19 | MIT (`scripts_notebooks_fossa/LICENSE`) |
| `scripts_notebooks_fossa_8f3e508/` | same repository, older commit | 8f3e5084798d226975e4f1109ea5c1b337bd4f6e | 2023-11-27 | MIT |

## What was copied

- `livecellpainting/`: the whole repository (7 notebooks, `README.md`, `environment.yml`).
- `scripts_notebooks_fossa/`: every analysis and profiling notebook and every helper module
  they import (`profiles/`, `pycombat_umap/`, `machine_learning/` (notebooks,
  `random_forest_utils.py`, `feat_importance_plot.py`), `individual_feature_and_statistics/`,
  `plot_map/`, `correlation_dose/`, `correlation_matrix/`, `visualizations/`,
  `statistics_example/`), plus `LICENSE`, `README.md`, `environment.yml`, `requirements.txt`,
  `setup.py`. Left out: Cellpose models, CellProfiler pipelines, `metadata/` (layout tools and
  Windows `.exe` files), `images/`, `vscode/`, `*.egg-info`. The one `.pyc` that is tracked in
  git under `profiles/__pycache__/` came along with `git archive` and is kept as is.
- `scripts_notebooks_fossa_8f3e508/machine_learning/random_forest_utils.py`: the version of the
  random-forest helper the figure notebooks were actually run with. The notebooks
  (`Figure3_AgNP/Random_Forest.ipynb`, `machine_learning/random_forest_iterations.ipynb`)
  unpack four return values (`X, all_feature_importances, aggregate_feature_importances, model`)
  and their saved outputs print "Mean Testing Accuracy". Only this version (8f3e508,
  2023-11-27, unchanged until 58006b6 on 2024-03-08) has that signature: a 75/25
  `train_test_split(random_state=42)` in every iteration. The HEAD version (ed1ae52) fits on all
  wells and returns three values, so the notebooks fail with it.

The two clones on `/project` (`/project/cell_paint_mono/scripts_notebooks_fossa` and the one
nested in `/project/cell_paint_mono/livecellpainting/`) are at the same commit.
