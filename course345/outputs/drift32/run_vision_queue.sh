#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/envs/sim311/bin/python
for arm in r18_base r18_smooth r18_combo; do
  mkdir -p "runs/drift32/vision/$arm"
  echo "[$(date '+%F %T')] START $arm" >> runs/drift32/vision/queue.log
  $PY -u -m study.drift32_vision "$arm" >> "runs/drift32/vision/$arm/train.log" 2>&1
  echo "[$(date '+%F %T')] DONE $arm" >> runs/drift32/vision/queue.log
done
