#!/usr/bin/env bash
# PROFILING of the cpg0039 subsets in the authors' pycytominer (0.2.0): two runs, AgNP (mean per
# well) and DILI (median per well), 3 plates x 2 series each. Then
# examples/cpg0039/profiling/prepare_figure_inputs.py does the authors' feature selection and pyComBat.
#
#   bash examples/cpg0039/profiling/run_profiling.sh [local|slurm] [OUTDIR]
set -euo pipefail
MODE=${1:-local}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
ROOT=${2:-/project/cell_paint_mono/downstream_reproduction/cpg0039/profiles}
for which in agnp dili; do
    OUT="$ROOT/$which"
    mkdir -p "$OUT"
    python3 "$REPO/examples/cpg0039/profiling/make_samplesheet.py" "$which" \
        "$REPO/configs/profiling/cpg0039/cpg0039_$which.yml" "$OUT/samplesheet.csv"
    bash "$REPO/scripts/hpc/run_profiling.sh" "$MODE" "$OUT" "$OUT/samplesheet.csv" \
        /project/cell_paint_mono/containers/apptainer/pycytominer-0.2.0.sif
done
