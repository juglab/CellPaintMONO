#!/bin/bash
# Plan and submit one CellProfiler run of one experiment (run on the login node).
#
#   scripts/hpc/cellprofiler_runs/submit.sh <experiment> original --predictions TREE [--runs_root DIR] [--test]
#   scripts/hpc/cellprofiler_runs/submit.sh <experiment> <run> [--predictions TREE] [--runs_root DIR] [--test]
#
# A run is one series: `original` (the original images, run once per experiment) or a
# prediction run (mmse, sample_0, ...; --predictions defaults to predictions_posterior/<run>).
# Plan the original run first: a prediction run checks its tree's originals against it
# (plan.py). Three Slurm arrays, each waiting for the previous one: illum (one task per
# plate folder), analysis (one task per chunk of FOVs), merge (one task per plate folder).
# Rerunning this script resubmits everything; finished tasks exit at once (DONE).
# --test (with --test_wells N): small end-to-end test in its own --runs_root (plan.py).
# Memory per step from plan/resources.env (sized from the first full run's sacct peaks);
# time limits are about twice the longest task of that run (analysis 69 min, illum 26 min,
# merge 30 min).
# Environment: MAX_RUNNING (simultaneous analysis tasks, default 400), PARTITION (cpuq).

set -euo pipefail
usage="usage: submit.sh <experiment> <run> [--predictions TREE] [--runs_root DIR] [--test [--test_wells N]]"
exp=${1:?$usage}; run=${2:?$usage}; shift 2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runs_root=/project/cell_paint_mono/cellprofiler_runs
args=("$@")
while [ $# -gt 0 ]; do
    case $1 in
        --runs_root) runs_root=$2; shift 2 ;;
        --predictions|--test_wells) shift 2 ;;
        --test) shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

python3 "$here/plan.py" "$exp" "$run" ${args[@]+"${args[@]}"}
plan=$runs_root/$run/$exp/plan
source "$plan/resources.env"
n_units=$(($(wc -l < "$plan/units.tsv") - 1))
n_chunks=$(($(wc -l < "$plan/chunks.tsv") - 1))
logs=$runs_root/$run/$exp/slurm_logs; mkdir -p "$logs"
common=(--parsable --partition="${PARTITION:-cpuq}" --cpus-per-task="$CPUS" --export=ALL,CP_RUNS_DIR="$here")

illum=$(sbatch "${common[@]}" --job-name="cp-$run-$exp-illum" --array=1-"$n_units" \
    --mem=2G --time=01:00:00 --output="$logs/illum_%A_%a.log" \
    "$here/run_step.sh" illum "$plan")
analysis=$(sbatch "${common[@]}" --job-name="cp-$run-$exp-analysis" --array=1-"$n_chunks"%"${MAX_RUNNING:-400}" \
    --mem="$MEM" --time=02:30:00 --output="$logs/analysis_%A_%a.log" \
    --dependency=afterany:"$illum" "$here/run_step.sh" analysis "$plan")
merge=$(sbatch "${common[@]}" --job-name="cp-$run-$exp-merge" --array=1-"$n_units" \
    --mem="$MERGE_MEM" --time=01:00:00 --output="$logs/merge_%A_%a.log" \
    --dependency=afterany:"$analysis" "$here/run_step.sh" merge "$plan")
echo "submitted $exp run $run: illum $illum ($n_units tasks), analysis $analysis ($n_chunks tasks), merge $merge ($n_units tasks)"
echo "logs: $logs"
