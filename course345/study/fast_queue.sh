#!/usr/bin/env bash
# Run from course345 on Linux. One persistent worker per lane.
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lane=$1
mkdir -p runs
exec 9>"runs/$lane.lock"
flock -n 9 || exit 0
echo $$ > "runs/$lane.pid"
case "$lane" in
  coords) list="gru transformer" ;;
  images) list="resnet18 densenet convnext vit" ;;
  *) exit 2;;
esac
run_one() {
  local name=$1 goal=$2 root="runs/$1"
  mkdir -p "$root"
  if [[ -s "$root/launch.pid" ]]; then
    local pid=$(cat "$root/launch.pid")
    while [[ -r /proc/$pid/cmdline ]] && grep -a -q 'study.fast_train' /proc/$pid/cmdline; do sleep 3; done
  fi
  local epoch=0
  if [[ -s "$root/epoch" ]]; then epoch=$(cat "$root/epoch"); fi
  if (( epoch >= goal )); then return; fi
  date -Is; echo "train $name to $goal"
  for b in 384 192; do
    if nice -n 8 python -u -m study.fast_train "$name" --batch "$b" --work "$root" --until "$goal" >> "$root/runner.log" 2>&1; then
      echo "complete $name $goal"; return
    fi
    tail -n 6 "$root/runner.log"; sleep 5
  done
  echo "failed training $name $goal"
}
for goal in 1 16; do
  for model in $list; do
    run_one "$model" "$goal"
    if [[ $goal == 16 && -s runs/$model/model.pt && ! -s runs/$model/results.json ]]; then
      for wait_eval in {1..60}; do [[ -f study/fast_eval.py ]] && break; sleep 5; done
      if ! nice -n 8 python -u -m study.fast_eval "$model" >> runs/$model/eval.log 2>&1; then
        echo "failed evaluation $model"; tail -n 8 runs/$model/eval.log
      fi
    fi
  done
done
date -Is
echo "lane finished $lane"

