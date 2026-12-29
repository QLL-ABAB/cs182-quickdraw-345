#!/usr/bin/env bash
set -euo pipefail
root=${1:-outputs/proxy}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u -m src.evaluation.perturb "$root" 8 first --limit 64
for eps in 8 4; do
  for location in first critical last; do
    python -u -m src.evaluation.perturb "$root" "$eps" "$location"
  done
done
echo "ATTACK_DONE"
