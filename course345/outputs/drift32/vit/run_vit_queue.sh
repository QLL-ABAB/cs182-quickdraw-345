#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/envs/sim311/bin/python
for arm in vit_base vit_combo; do
  echo "[$(date '+%F %T')] START $arm" >> runs/drift32/vit/queue.log
  $PY -u -m study.drift32_vit "$arm" >> "runs/drift32/vit/$arm/train.log" 2>&1
  echo "[$(date '+%F %T')] DONE $arm" >> runs/drift32/vit/queue.log
done
