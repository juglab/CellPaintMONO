#!/bin/bash
# Feature fidelity of one prediction run against the original run, every group of the four
# experiments (run on the login node, after the CellProfiler merges of both runs are done).
#
#   examples/cellprofiler_runs/submit_fidelity.sh <run> [group index ...]
#
# Plans the groups, then submits per group: merge, the shared yardstick (once across runs; a
# DONE or still-queued yardstick is reused) and the fidelity analysis. Group indices are rows of
# <runs_root>/<run>/fidelity/groups.tsv (default: all). Rerunning resubmits only what is missing.
# Environment: RUNS_ROOT (/project/cell_paint_mono/cellprofiler_runs), PARTITION (cpuq),
# FID_MEM (40G), FID_CPUS (1), FID_TIME (24:00:00), YARD_MEM (40G), YARD_TIME (12:00:00).

set -euo pipefail
run=${1:?usage: submit_fidelity.sh <run> [group index ...]}; shift
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
runs_root=${RUNS_ROOT:-/project/cell_paint_mono/cellprofiler_runs}
py=$repo/.venv/bin/python
groups=$runs_root/$run/fidelity/groups.tsv

cd "$repo"
"$py" "$here/fidelity_inputs.py" plan "$run" --runs_root "$runs_root"
n=$(($(wc -l < "$groups") - 1))
[ "$n" -gt 0 ] || { echo "no fidelity groups ready for run $run" >&2; exit 1; }
if [ $# -gt 0 ]; then indices=("$@"); else indices=($(seq 1 "$n")); fi
tasks=$(IFS=,; echo "${indices[*]}")
logs=$runs_root/$run/fidelity/logs; mkdir -p "$logs"
common=(--parsable --partition="${PARTITION:-cpuq}" --chdir="$repo" --kill-on-invalid-dep=yes)

# column <name> of the row of group <index> in groups.tsv
column() {
    awk -F'\t' -v i="$1" -v name="$2" \
        'NR==1{for(k=1;k<=NF;k++) if($k==name) c=k; next} $1==i {print $c}' "$groups"
}

merge=$(sbatch "${common[@]}" --job-name="fid-$run-merge" --array="$tasks" --cpus-per-task=1 \
    --mem=40G --time=03:00:00 --output="$logs/merge_%A_%a.log" \
    --wrap="$py $here/fidelity_inputs.py merge $run --runs_root $runs_root")
echo "submitted run $run: merge $merge (tasks $tasks); logs: $logs"

for i in "${indices[@]}"; do
    cfg=$(column "$i" config); yard=$(column "$i" yardstick); parts=$(column "$i" yardstick_parts)
    name="$(column "$i" experiment)/$(column "$i" group)"
    [ -n "$cfg" ] || { echo "no group $i in $groups" >&2; exit 1; }
    after="afterok:${merge}_$i"
    if [ -f "$yard/DONE" ]; then
        ynote="yardstick done"
    elif [ -f "$yard/SUBMITTED" ] && squeue -h -j "$(cat "$yard/SUBMITTED")" 2>/dev/null | grep -q .; then
        ystick=$(cat "$yard/SUBMITTED"); after="$after:$ystick"
        ynote="yardstick queued by another run ($ystick)"
    else
        mkdir -p "$yard/logs"
        ystick=$(sbatch "${common[@]}" --job-name="fid-yardstick-${name/\//-}" --array=1-"$parts" \
            --cpus-per-task=1 --mem="${YARD_MEM:-40G}" --time="${YARD_TIME:-12:00:00}" \
            --output="$yard/logs/part_%a_%A.log" --dependency="$after" \
            --wrap="$py scripts/fidelity/yardstick.py --config $cfg")
        echo "$ystick" > "$yard/SUBMITTED"; after="$after:$ystick"
        ynote="yardstick $ystick ($parts parts)"
    fi
    fidelity=$(sbatch "${common[@]}" --job-name="fid-$run-$i" --cpus-per-task="${FID_CPUS:-1}" \
        --mem="${FID_MEM:-40G}" --time="${FID_TIME:-24:00:00}" --output="$logs/fidelity_${i}_%j.log" \
        --dependency="$after" \
        --wrap="echo config: $cfg; $py scripts/fidelity/run_all.py --config $cfg")
    echo "  $i $name: $ynote, fidelity $fidelity"
done
