#!/bin/bash
# Feature fidelity of one prediction run against the original run, every group of the four
# experiments (run on the login node, after the CellProfiler merges of both runs are done).
#
#   scripts/hpc/cellprofiler_runs/submit_fidelity.sh <run> [group index ...]
#
# Writes the group plan and configs (fidelity_inputs.py plan <run>), then submits two
# arrays: merge (one task per group: the group's plate exports into one export per run;
# the original run's are merged once and shared by every prediction run) and fidelity
# (one task per group: scripts/fidelity/run_all.py on that group's config). Without group
# indices every group runs; with indices (see <runs_root>/<run>/fidelity/groups.tsv) only
# those. Finished merges are skipped (DONE).
# Environment: RUNS_ROOT (/project/cell_paint_mono/cellprofiler_runs), PARTITION (cpuq),
# FID_MEM (128G).

set -euo pipefail
run=${1:?usage: submit_fidelity.sh <run> [group index ...]}; shift
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
runs_root=${RUNS_ROOT:-/project/cell_paint_mono/cellprofiler_runs}
py=$repo/.venv/bin/python
groups=$runs_root/$run/fidelity/groups.tsv

cd "$repo"
"$py" "$here/fidelity_inputs.py" plan "$run" --runs_root "$runs_root"
n=$(($(wc -l < "$groups") - 1))
[ "$n" -gt 0 ] || { echo "no fidelity groups ready for run $run" >&2; exit 1; }
tasks=1-$n
[ $# -gt 0 ] && tasks=$(IFS=,; echo "$*")
logs=$runs_root/$run/fidelity/logs; mkdir -p "$logs"
common=(--parsable --partition="${PARTITION:-cpuq}" --chdir="$repo")

merge=$(sbatch "${common[@]}" --job-name="fid-$run-merge" --array="$tasks" --cpus-per-task=1 \
    --mem=128G --time=06:00:00 --output="$logs/merge_%A_%a.log" \
    --wrap="$py $here/fidelity_inputs.py merge $run --runs_root $runs_root")
config="awk -F'\t' -v i=\$SLURM_ARRAY_TASK_ID 'NR==1{for(k=1;k<=NF;k++) if(\$k==\"config\") c=k; next} \$1==i {print \$c}' $groups"
fidelity=$(sbatch "${common[@]}" --job-name="fid-$run-run" --array="$tasks" --cpus-per-task=4 \
    --mem="${FID_MEM:-128G}" --time=24:00:00 --output="$logs/fidelity_%A_%a.log" \
    --dependency=aftercorr:"$merge" \
    --wrap="cfg=\$($config); echo config: \$cfg; $py scripts/fidelity/run_all.py --config \$cfg")
echo "submitted run $run: merge $merge and fidelity $fidelity (tasks $tasks); logs: $logs"
