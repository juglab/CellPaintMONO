# Examples: our four Cell Painting datasets

Everything here is set up for the four datasets we ran MicroSplit on (cpg0000,
cpg0029, cpg0036, cpg0039; see the main [README](../README.md#datasets)). Each file
uses their pipelines, plates, groups and folders on `/project/cell_paint_mono/`.
The general code it calls lives in `cellpaintmono/`.

| Path | What it is |
|---|---|
| `cellprofiler_pipelines/` | Each dataset's CellProfiler pipelines, and the variants we generate from them that keep only the channels MicroSplit unmixes ([README](cellprofiler_pipelines/README.md)). |
| `cellprofiler_runs/` | Runs each dataset's own CellProfiler pipelines on the original and predicted images with Slurm, then builds the fidelity inputs ([README](cellprofiler_runs/README.md)). |
| `feature_fidelity_experiments.ipynb` | Original vs MicroSplit for all four datasets (11 groups): the report figures per group, mmse vs the posterior samples, the datasets side by side. Reads the saved fidelity tables only. |
| `posterior_uncertainty.ipynb` | Do the five posterior samples disagree where the prediction is wrong? Error, uncertainty and calibration per CellProfiler feature, across all four datasets. |
| `feature_fidelity_validation.ipynb` | Checks the fidelity analysis itself on the 10-image test set. |
| `compare_experiments.py` | Puts the summary tables of every fidelity group of one run side by side: `python examples/compare_experiments.py --run mmse`. |
| `real_runs.py` | Reads the saved fidelity runs for the notebooks (paths, groups, the groups left out). |
| `posterior_uncertainty.py` | Per-group tables for `posterior_uncertainty.ipynb`: `python examples/posterior_uncertainty.py cpg0036 U2OS`. |
| `build_*_notebook.py` | Write the two real-data notebooks. Run one, then `jupyter nbconvert --to notebook --execute --inplace examples/<notebook>.ipynb`. |

The notebooks are stored without outputs. Run them where `/project/cell_paint_mono/`
can be read. Jupyter starts in this folder, which lets them import `real_runs`.

The notebooks look at all four datasets together, so they sit here rather than in
a folder per dataset.
