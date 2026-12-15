#!/bin/bash
# usage: run_nb.sh <env> <notebook>...  executes notebooks in place, in examples/cpg0000
ENV=/home/diya.srivastava/miniforge3/envs/$1; shift
cd /home/diya.srivastava/Desktop/repos/CellPaintMONO/examples/cpg0000
LOG=/project/cell_paint_mono/downstream_reproduction/cpg0000/original_full/logs; mkdir -p $LOG
for nb in "$@"; do
  echo "$(date +%F_%T) start $nb ($ENV)" | tee -a $LOG/run.log
  /usr/bin/time -v env PATH=$ENV/bin:$PATH PYTHONNOUSERSITE=1 $ENV/bin/python -m nbconvert --to notebook --execute --inplace \
     --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$nb" > $LOG/${nb%.ipynb}.log 2>&1
  rc=$?; echo "$(date +%F_%T) end $nb exit=$rc" | tee -a $LOG/run.log
done
