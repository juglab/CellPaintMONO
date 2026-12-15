#!/usr/bin/env bash
# Run the cpg0029 working-copy notebooks on the published data (task A3), in dependency order.
# Outputs (CSV) go to /project/cell_paint_mono/downstream_reproduction/cpg0029/original_full/;
# the executed notebooks (figures inline) replace the working copies in place.
# Usage: bash run_working_copies.sh [notebook ...]   (default: all, in order)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV=cpm-cpg0029
PREFIX="$(conda run -n $ENV python -c 'import sys;print(sys.prefix)')"
LOG=/project/cell_paint_mono/downstream_reproduction/cpg0029/logs
mkdir -p "$LOG"
ORDER=(
  repo_root/Analysis_redo.ipynb
  PhenotypicActivity.ipynb
  PhenotypicDistinctiveness.ipynb
  PhenotypicDistinctiveness_siscpds_noteliminated_supplementary.ipynb
  mAP_of_individual_compounds.ipynb
  mAP_of_individual_compounds_PhenotypicDistinctiveness.ipynb
  FractionRetreived.ipynb
  ComparisonOfDyeSets.ipynb
  ComparisonOfDyeSets_supplementary.ipynb
  Cellcounts_supplementary.ipynb
  Subset.ipynb
  PhenotypicActivity_EarlyTimePoint.ipynb
  PhenotypicDistinctiveness_EarlyTimePoint.ipynb
  mAP_of_individual_compounds_EarlyTimePoint.ipynb
  mAP_of_individual_compounds_EarlyTimePoint_PhenotypicDistinctiveness.ipynb
  repo_root/Figures_for_the_poster.ipynb
  # EarlyTimepointResults has its to_csv lines commented out: it reads the early-time-point
  # wrt_Control / wrt_Treatment files that Figures_for_the_poster writes, so it runs after it
  repo_root/EarlyTimepointResults.ipynb
)
[ $# -gt 0 ] && ORDER=("$@")
for nb in "${ORDER[@]}"; do
  dir="$HERE/$(dirname "$nb")"; name="$(basename "$nb" .ipynb)"
  echo "== $nb $(date +%T)"
  # --allow-errors: run every cell; errors are kept in the notebook and listed in REPRODUCTION_CHECK.md
  # the env's own python and kernel (registered in the env prefix as "cpm-cpg0029"); user site-packages ignored
  ( cd "$dir" && PYTHONNOUSERSITE=1 JUPYTER_PATH="$PREFIX/share/jupyter" "$PREFIX/bin/python" -m nbconvert \
      --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.timeout=3600 \
      --ExecutePreprocessor.kernel_name=cpm-cpg0029 "$name.ipynb" ) > "$LOG/$name.log" 2>&1
  echo "   exit $? ; errors in notebook: $(grep -c '"output_type": "error"' "$dir/$name.ipynb")"
done
