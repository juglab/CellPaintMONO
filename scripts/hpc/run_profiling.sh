#!/usr/bin/env bash
# Run the PROFILING step for one samplesheet, locally or via a small Slurm head job (always -resume).
#
#   bash scripts/hpc/run_profiling.sh local|slurm OUTDIR SAMPLESHEET CONTAINER [extra nextflow args]
set -euo pipefail
MODE=$1 OUT=$2 SHEET=$3 CONTAINER=$4
shift 4
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ARGS=(--profiling_input "$SHEET" --pycytominer_container "$CONTAINER"
      --outdir "$OUT" -work-dir "$OUT/work" -resume "$@")
cd "$OUT"
if [ "$MODE" = slurm ]; then
    NXF_OPTS="-Xms256m -Xmx2g" sbatch --job-name="profiling-$(basename "$(dirname "$OUT")")" \
        --cpus-per-task=1 --mem=4G --time=1-00:00:00 --output="$OUT/nextflow_head_%j.log" \
        "$REPO/scripts/hpc/nextflow_head.sbatch" -profile apptainer,slurm "${ARGS[@]}"
else
    nextflow run "$REPO/main.nf" -profile apptainer "${ARGS[@]}"
fi
