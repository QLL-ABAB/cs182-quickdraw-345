#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/envs/sim311/bin/python
for arm in smooth_only geometry ink; do
  $PY -u -m study.tta32_wait "$arm" >> "runs/drift32/tta_wait/${arm}.log" 2>&1
done
