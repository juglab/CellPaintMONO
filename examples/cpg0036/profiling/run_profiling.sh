#!/usr/bin/env bash
# PROFILING of the cpg0036 subsets: 5 site/cell-line sets x plate B1001 x 4 replicates x 2 series
# (40 rows). Per-cell outlier filter (HBOS, paper Methods) + per-well median in pycytominer 0.2.0
# (configs/profiling/cpg0036/cpg0036.yml). Then examples/cpg0036/profiling/prepare_figure_inputs.py
# adds the compound labels and normalises with the authors' notebook code.
#
#   bash examples/cpg0036/profiling/run_profiling.sh [local|slurm] [OUTDIR]
set -euo pipefail
MODE=${1:-local}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${2:-/project/cell_paint_mono/downstream_reproduction/cpg0036/profiles}
mkdir -p "$OUT"
python3 "$REPO/examples/cpg0036/profiling/make_samplesheet.py" "$REPO/configs/profiling/cpg0036/cpg0036.yml" "$OUT/samplesheet.csv"
bash "$REPO/scripts/hpc/run_profiling.sh" "$MODE" "$OUT" "$OUT/samplesheet.csv" \
    /project/cell_paint_mono/containers/apptainer/pycytominer-0.2.0.sif
