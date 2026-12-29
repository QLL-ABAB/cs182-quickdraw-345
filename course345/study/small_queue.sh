#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs
exec 9>runs/small.lock
flock -n 9 || exit 0
echo $$ > runs/small.pid
if [[ -s small_warm.pid ]]; then
  pid=$(cat small_warm.pid)
  while [[ -r /proc/$pid/cmdline ]] && grep -aq 'study.small_long' /proc/$pid/cmdline; do sleep 3; done
fi
for task in 32:17 32:20 128:17 128:20 32:32 32:50 128:32 128:50; do
  side=${task%:*}; epoch=${task#*:}
  test -s "small_cache/$side.ready" || exit 1
  for m in gray order aug; do
    work=runs/small_${m}_$side
    mkdir -p "$work"
    if [[ ! -s "$work/epoch" ]] || (( $(cat "$work/epoch") < epoch )); then
      date -Is
      echo "$m $side until $epoch"
      if ! nice -n 10 python -u -m study.small_long "$m" "$side" "$epoch" >> "$work/train.log" 2>&1; then
        tail -n 4 "$work/train.log"
        nice -n 10 python -u -m study.small_long "$m" "$side" "$epoch" --micro 96 >> "$work/train.log" 2>&1 || echo "FAILED $m $task"
      fi
    fi
  done
  if [[ $epoch == 20 || $epoch == 50 ]]; then
    if [[ ! -s runs/small_ensemble_${side}/results${epoch}.json ]]; then
      echo "joint evaluation $side $epoch"
      nice -n 10 python -u -m study.small_long eval "$side" "$epoch" >>runs/small_eval.log 2>&1 || echo "FAILED eval $task"
    fi
  fi
done
date -Is; echo "small models done"

