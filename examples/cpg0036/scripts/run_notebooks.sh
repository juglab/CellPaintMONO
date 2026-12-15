#!/usr/bin/env bash
# Run the A3 working copies (cpg0036) in place, in env cpm-cpg0036, one after the other.
# Usage: run_notebooks.sh <notebook relative to examples/cpg0036> ...
# Figure files the notebooks save go to examples/cpg0036/.figures_tmp/ (delete afterwards).
# Errors inside a notebook do not stop it (--allow-errors); they stay visible in the outputs.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=/project/cell_paint_mono/downstream_reproduction/cpg0036/original_full
LOG=/project/cell_paint_mono/downstream_reproduction/cpg0036/logs
mkdir -p "$OUT/results/ProfileViz" "$OUT/revision_results/ProfileViz" "$LOG"   # the authors had ProfileViz/ sub-folders
for nb in "$@"; do
  mkdir -p "$HERE/.figures_tmp/figures/QC_Viz" "$HERE/.figures_tmp/revision_figures"
  name=$(echo "$nb" | tr '/' '__')
  start=$(date +%s)
  echo "$(date -Is) START $nb" >> "$LOG/run_notebooks.log"
  ( cd "$HERE/$(dirname "$nb")" && \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 conda run --no-capture-output -n cpm-cpg0036 \
      python -m nbconvert --to notebook --execute --inplace --allow-errors \
      --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
      "$(basename "$nb")" ) > "$LOG/$name.log" 2>&1
  rc=$?
  echo "$(date -Is) END $nb rc=$rc $(( $(date +%s) - start ))s" >> "$LOG/run_notebooks.log"
  # figure files in .figures_tmp are temporary; delete the folder when all runs are done
done
