#!/usr/bin/env bash
# PROFILING of the cpg0000 subsets: 2 designs x 2 cell lines x 20 plates x 2 series (160 rows),
# the authors' recipe settings (configs/profiling/cpg0000/cpg0000.yml) in their pycytominer
# (commit 36241269). Feature selection runs per design over all its subset plates (both cell lines).
#
#   bash examples/cpg0000/profiling/run_profiling.sh [local|slurm] [OUTDIR]
#
# local: runs here. slurm: submits a small Nextflow head job that sends each task to Slurm
# (scripts/hpc/run_profiling.sh). Running again from the same OUTDIR resumes.
set -euo pipefail
MODE=${1:-local}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${2:-/project/cell_paint_mono/downstream_reproduction/cpg0000/profiles}
mkdir -p "$OUT"
python3 "$REPO/examples/cpg0000/profiling/make_samplesheet.py" "$REPO/configs/profiling/cpg0000/cpg0000.yml" "$OUT/samplesheet.csv"
bash "$REPO/scripts/hpc/run_profiling.sh" "$MODE" "$OUT" "$OUT/samplesheet.csv" \
    /project/cell_paint_mono/containers/apptainer/pycytominer-36241269.sif
