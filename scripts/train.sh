#!/usr/bin/env bash
set -euo pipefail
root=${1:-outputs/proxy}
run() {
  local name="$1"
  shift
  echo "$(date -Is) $name"
  python -u -m src.models.train "$root" "$@" >"$root/$name.log" 2>&1
  tail -2 "$root/$name.log"
}
if [[ ${2:-} == smoke ]]; then
  run smoke gray --epochs 2
  exit
fi
for mode in gray order aug; do run "${mode}42" "$mode"; done
for fold in 0 1 2; do run "gray42_fold$fold" gray --fold "$fold"; done
for seed in 43 44; do
  for mode in gray order aug; do run "$mode$seed" "$mode" --seed "$seed"; done
done
echo "QUEUE_DONE"
