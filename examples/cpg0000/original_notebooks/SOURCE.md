# Source of these files

Byte-identical copies of the authors' code. Do not edit; working copies are one folder up.

| | |
|---|---|
| Repository | https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods |
| Commit | `56845c7` (Merge pull request #97, 2025-02-14), the HEAD of the local clone `/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods` |
| Commit cited in the paper | `6ba3fcd1495d9e844e4607373a568641981ffcd8`. From 6ba3fcd to 56845c7 only `benchmark/7.create-tables.ipynb` and the outputs of `3.generate-umap-figure.ipynb` changed. |
| Submodule `profiling-recipe/` | https://github.com/jump-cellpainting/profiling-recipe @ `342789895ec349a16ed38ccee1d6385e89063029` (2021-12-15) |
| Licence | code BSD 3-Clause (`LICENSE_BSD3.md`), data CC0 (`LICENSE_CC0.md`); profiling-recipe BSD 3-Clause (`profiling-recipe/LICENSE`) |
| Date copied | 2026-12-13 |
| How copied | `git show HEAD:<path>` for every file, so the copies are the committed versions. The clone's working tree has re-executed versions of several notebooks (see below); those were **not** copied. Checked with `git hash-object` = `git rev-parse HEAD:<path>`. |

## What is here

- `benchmark/*.ipynb`, `benchmark/utils.py`, `benchmark/environment.yml`: the analysis notebooks.
- `benchmark/old_notebooks_v1/`, `benchmark/old_notebooks_v2/`: the authors' superseded notebooks (not used for the paper).
- `visualization/*.ipynb`: plate-map and clinical-phase figures.
- `config_files/`: the profiling-recipe configs; `profiling-recipe/`: the recipe code (`profiles/*.py`, `scripts/`, `config_template.yml`, `environment.yml`).
- `environment.yml` (repo root, profiling env), `datasplits/1.create-data-splits.Rmd`, `deep_profiles/utils/build_profiles.py`.

Not copied: data and outputs (`profiles/`, `benchmark/input/`, `benchmark/output/`, figures), `pipelines/` (CellProfiler), `run.sh`.

## State of the local clone (not part of the copies)

`git status` in the clone shows re-executed notebooks (`0`, `1.0`, `1.1`, `1.2`, `2`, `3`, `8`) and regenerated
outputs (`benchmark/output/cellprofiler_*`, `compound_genetic_perturbation_cosine_similarity.csv`,
`for_paper/Figure_5a_source.csv`, `for_paper/Figure_5b_source.csv`), from earlier reruns in Feb/Mar 2026.
The published values used in `../REPRODUCTION_CHECK.md` are therefore read with `git show HEAD:<path>`, not
from the working tree. The `profiles/` files show as modified only because real files replaced the Git LFS
pointers; all 357 files of `2020_11_04_CPJUMP1` match their LFS sha256 (checked 2026-12-13).
