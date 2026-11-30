#!/bin/bash -l
# One step of the CellProfiler runs, for one array task (see submit.sh, plan.py).
#
#   run_step.sh illum    <plan_dir> [task]   # unit <task>: illum pipeline + analysis load_data
#   run_step.sh analysis <plan_dir> [task]   # chunk <task>: analysis pipeline on its FOVs
#   run_step.sh merge    <plan_dir> [task]   # unit <task>: merge its chunks into merged/
#
# task defaults to SLURM_ARRAY_TASK_ID. Each step writes a DONE file and is skipped when
# it exists, so failed tasks can be resubmitted without redoing finished ones.
# Layout per unit: <out_dir>/{illum/, load_data_illum.csv, load_data_analysis.csv,
# chunks/<first>-<last>/, merged/, logs/}.

set -euo pipefail
step=${1:?step}; plan=${2:?plan dir}; task=${3:-${SLURM_ARRAY_TASK_ID:?task}}
# Slurm runs a copy of this script from its spool folder, so submit.sh passes the real folder.
here=${CP_RUNS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
[ -f "$here/make_load_data.py" ] || { echo "scripts not found in $here (set CP_RUNS_DIR)" >&2; exit 2; }
repo=$(cd "$here/../../.." && pwd)

field() {  # field <tsv> <row number (1-based, after header)> <column name>
    awk -F'\t' -v r="$2" -v c="$3" '{sub(/\r$/, "")} NR==1{for(i=1;i<=NF;i++) if($i==c) k=i; if(!k){print "no column " c > "/dev/stderr"; exit 1}; next} NR==r+1{print $k; found=1} END{if(!found) exit 1}' "$1"
}

if [ "$step" = analysis ]; then
    unit=$(field "$plan/chunks.tsv" "$task" unit)
    first=$(field "$plan/chunks.tsv" "$task" first)
    last=$(field "$plan/chunks.tsv" "$task" last)
else
    unit=$task
fi
u() { field "$plan/units.tsv" "$unit" "$1"; }
out=$(u out_dir); image=$(u image); rename=$(u rename); keep=$(u keep); float32=$(u float32)
read -r -a cp_args <<< "$(u cp_args)"
binds=(); b=$(u binds); [ -n "$b" ] && binds=(-B "$b")
mkdir -p "$out/logs"

# Container scratch on node-local disk (bound into the container), home and numba cache in it.
tmp=$(mktemp -d "${TMPDIR:-/tmp}/cp_${step}_${unit}_XXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/home" "$tmp/tmp"
command -v apptainer >/dev/null || module load apptainer/1.1.9
run() {
    apptainer exec -B /project -B "$repo" -B "$out" -B "$tmp" ${binds[@]+"${binds[@]}"} --home "$tmp/home" \
        --env TMPDIR="$tmp/tmp",PYTHONNOUSERSITE=1,NUMBA_CACHE_DIR="$tmp/numba",OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
        --env NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" \
        "$image" "$@"
}
cp_python() { run sh -c 'head -n 1 "$(command -v cellprofiler)"' | sed -e 's/^#! *//' -e 's/^\/usr\/bin\/env  *//'; }

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  step: $step  task: $task  unit: $unit  start: $(date -Is)"
echo "unit: $(u plate_dir) [$(u series), $(u dtype)]  CellProfiler $(u version)"

case $step in
illum)
    [ -f "$out/illum/DONE" ] && { echo "already done"; exit 0; }
    rm -rf "$out/illum"; mkdir -p "$out/illum"
    py=$(cp_python)
    run "$py" "$here/make_load_data.py" illum --input "$(u source_csv)" --output "$out/load_data_illum.csv" \
        --keep "$keep" --float32 "$float32"
    run cellprofiler ${cp_args[@]+"${cp_args[@]}"} -c -r -p "$(u illum_pipe)" \
        --data-file "$out/load_data_illum.csv" -o "$out/illum" > "$out/logs/illum.log" 2>&1 \
        || { tail -n 40 "$out/logs/illum.log"; exit 1; }
    run "$py" "$here/make_load_data.py" analysis --input "$(u source_csv)" \
        --output "$out/load_data_analysis.csv" --illum_dir "$out/illum" --rename "$rename" \
        --keep "$keep" --float32 "$float32"
    sha256sum "$(u illum_pipe)" "$(u analysis_pipe)" > "$out/illum/pipelines.sha256"
    touch "$out/illum/DONE" ;;
analysis)
    d=$out/chunks/$(printf '%05d-%05d' "$first" "$last")
    [ -f "$d/DONE" ] && { echo "already done"; exit 0; }
    [ -f "$out/illum/DONE" ] || { echo "illum step of unit $unit not done" >&2; exit 1; }
    rm -rf "$d"; mkdir -p "$d"
    echo "image sets $first to $last"
    run cellprofiler ${cp_args[@]+"${cp_args[@]}"} -c -r -p "$(u analysis_pipe)" \
        --data-file "$out/load_data_analysis.csv" -f "$first" -l "$last" -o "$d" > "$d/analysis.log" 2>&1 \
        || { tail -n 40 "$d/analysis.log"; exit 1; }
    [ -f "$d/Image.csv" ] || { echo "no Image.csv written" >&2; exit 1; }
    touch "$d/DONE" ;;
merge)
    [ -f "$out/merged/DONE" ] && { echo "already done"; exit 0; }
    n_expected=$(awk -F'\t' -v u="$unit" 'NR>1 && $2==u' "$plan/chunks.tsv" | wc -l)
    n_done=$(ls "$out"/chunks/*/DONE 2>/dev/null | wc -l)
    [ "$n_done" -eq "$n_expected" ] || { echo "only $n_done of $n_expected chunks done" >&2; exit 1; }
    rm -rf "$out/merged"
    "$repo/.venv/bin/python" -m cellpaintmono.workflow.merge_exports --output "$out/merged" "$out"/chunks/*/
    n_images=$(($(wc -l < "$out/merged/Image.csv") - 1))
    [ "$n_images" -eq "$(u n_fovs)" ] || { echo "merged $n_images images, expected $(u n_fovs)" >&2; exit 1; }
    touch "$out/merged/DONE" ;;
*) echo "unknown step: $step" >&2; exit 2 ;;
esac
echo "done: $(date -Is)"
