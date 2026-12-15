#!/usr/bin/env bash
# PROFILING of the two cpg0029 subset series (Original (subset), MicroSplit (subset) mmse),
# 5 plates each, with the authors' recipe settings (configs/profiling/cpg0029/cpg0029.yml) in
# their pycytominer (commit 36241269) container.
#
#   bash examples/cpg0029/profiling/run_profiling.sh [local|slurm] [OUTDIR]
set -euo pipefail
MODE=${1:-local}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${2:-/project/cell_paint_mono/downstream_reproduction/cpg0029/profiles}
mkdir -p "$OUT"
sed "s#\${CONFIG}#${REPO}/configs/profiling/cpg0029/cpg0029.yml#" \
    "$REPO/examples/cpg0029/profiling/samplesheet.template.csv" > "$OUT/samplesheet.csv"
bash "$REPO/scripts/hpc/run_profiling.sh" "$MODE" "$OUT" "$OUT/samplesheet.csv" \
    /project/cell_paint_mono/containers/apptainer/pycytominer-36241269.sif
