#!/usr/bin/env bash
set -euo pipefail
root=${1:-outputs/proxy}
mode=${2:-gray}
case "$mode" in
  gray) seeds="43 44" ;;
  order) seeds="42 43 44" ;;
  *) exit 2 ;;
esac
for seed in $seeds; do
  for fold in 0 1 2; do
    tag="$mode${seed}_fold$fold"
    echo "$(date -Is) $tag"
    python -u -m src.models.train "$root" "$mode" --seed "$seed" --fold "$fold" >"$root/$tag.log" 2>&1
    tail -2 "$root/$tag.log"
  done
done
echo "FOLDS_DONE"
