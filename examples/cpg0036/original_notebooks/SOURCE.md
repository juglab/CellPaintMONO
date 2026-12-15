# Source of these files

Byte-identical copies of the authors' analysis code for cpg0036 (Wolff et al., iScience 28,
112445, 2025; doi:10.1016/j.isci.2025.112445). Nothing in this folder has been changed.

| | |
|---|---|
| Repository | https://github.com/schmiedc/EU-OS_bioactives |
| Commit | `3e2c3514e78e53a4582730cbc524c662138f3491` ("Merge pull request #1 from schmiedc/Revision", 2025-01-31) |
| Local clone | `/project/cell_paint_mono/EU-OS_bioactives` (read-only) |
| Licence | MIT, Copyright (c) 2024 Christopher Schmied (`LICENSE` in this folder) |
| Copied | 2026-12-13, with `git archive HEAD` (every tracked file, sub-folders kept, no `.git`, no `__pycache__`) |
| Code authors | Carsten Beese and Christopher Schmied |

All 47 tracked files were checked with `cmp` against the clone after copying.

## Contents

- `Analysis_FMP/`, `Analysis_IMTM/`, `Analysis_MEDINA/`, `Analysis_USC/`: per-site profiling
  notebooks (`1_Collect`, `2_Normalization`, `3_Feature-Selection_Filters`; FMP also
  `4_Comparison_Cell_Lines`, `5_Missing_Toxicity`).
- `CellNumber.ipynb`, `Characterize_Bioactive.ipynb`, `UMAP_Viz.ipynb`, `Batch_QCViz.ipynb`.
- `Revision/`: notebooks added during the journal revision (cross-site comparison, percent
  matching, senescence UMAPs, ...).
- `utility_functions.py`: the authors' helper module, imported by most notebooks as `UTIL`.
- `environment.yml`: the authors' conda environment (`vspaint`, python 3.9.16, pycytominer 0.2.0).
- `README.md`, `LICENSE`, `images/`.

## One file differs from the Zenodo copy of the same code

`Revision/CheckIndividualCompounds/Tubulin_U2OS.ipynb` is **empty (0 bytes) in the git
repository** at this commit. The code deposit on Zenodo (record 14776021,
`Profile_Analysis.zip`, which is otherwise identical to this commit) has a 3,551-byte version: an
interactive lasso selection (`%matplotlib qt`) on the published UMAP
`revision_results/2025-01-23_FMP_U2OS_UMAP.csv` that writes `compound_analysis/U2OS_nocodazole_cluster.csv`.
That Zenodo version is kept, also unchanged, in `_zenodo_14776021_only/Revision/CheckIndividualCompounds/`.
