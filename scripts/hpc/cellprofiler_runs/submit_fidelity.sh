#!/bin/bash
# Feature fidelity of every group of the four experiments (run on the login node, after
# all CellProfiler merges are done).
#
#   scripts/hpc/cellprofiler_runs/submit_fidelity.sh [group index ...]
#
# Writes the group plan and configs (fidelity_inputs.py plan), then submits two arrays:
# merge (one task per group: the group's plate exports into one export per series) and
# fidelity (one task per group: scripts/fidelity/run_all.py on that group's config).
# Without arguments every group runs; with indices (see fidelity_groups.tsv) only those.
# Finished merges are skipped (DONE). Environment: PARTITION (cpuq), FID_MEM (128G).

set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
root=/project/cell_paint_mono/cellprofiler_runs
py=$repo/.venv/bin/python

cd "$repo"
"$py" "$here/fidelity_inputs.py" plan
n=$(($(wc -l < "$root/fidelity_groups.tsv") - 1))
tasks=1-$n
[ $# -gt 0 ] && tasks=$(IFS=,; echo "$*")
logs=$root/fidelity_logs; mkdir -p "$logs"
common=(--parsable --partition="${PARTITION:-cpuq}" --chdir="$repo")

merge=$(sbatch "${common[@]}" --job-name=fid-merge --array="$tasks" --cpus-per-task=1 \
    --mem=128G --time=06:00:00 --output="$logs/merge_%A_%a.log" \
    --wrap="$py $here/fidelity_inputs.py merge")
fidelity=$(sbatch "${common[@]}" --job-name=fid-run --array="$tasks" --cpus-per-task=4 \
    --mem="${FID_MEM:-128G}" --time=24:00:00 --output="$logs/fidelity_%A_%a.log" \
    --dependency=aftercorr:"$merge" \
    --wrap="cfg=\$(awk -F'\t' -v i=\$SLURM_ARRAY_TASK_ID 'NR>1 && \$1==i {print \$7}' $root/fidelity_groups.tsv); echo config: \$cfg; $py scripts/fidelity/run_all.py --config \$cfg")
echo "submitted merge $merge and fidelity $fidelity (tasks $tasks); logs: $logs"
