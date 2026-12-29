#!/bin/bash
# Run from a new directory with study/, fastdata/ and a base16/ link to original runs.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
lane=$1
mkdir -p runs
exec 8>"runs/$lane.lock"
flock -n 8 || exit 0
echo $$ > "runs/$lane.pid"
case "$lane" in
  seq) models="transformer gru"; stages="17 20 32 50" ;;
  image) models="resnet18 convnext vit densenet"; stages="17 20 32 50" ;;
  control) models="resnet18 convnext vit densenet"; stages="17 20" ;;
  *) exit 2 ;;
esac
if [[ "$lane" == image ]]; then
    for j in {1..120}; do test -s fastdata/gray128.done && break; sleep 5; done
    test -s fastdata/gray128.done || exit 1
fi
for epoch in $stages; do
  for m in $models; do
    root=runs/$m
    side=64
    [[ $lane == control ]] && root=runs/${m}_64
    [[ $lane == image ]] && side=128
    mkdir -p "$root"
    date -Is; echo "$root side=$side end=$epoch"
    if [[ ! -s "$root/epoch" ]] || (( $(cat "$root/epoch") < epoch )); then
      if ! nice -n 8 python -u -m study.fast_train "$m" --work "$root" --extend-from "base16/$m" --side "$side" --until "$epoch" --epochs 50 --fraction .39 >>"$root/train.log" 2>&1; then
        tail -n 5 "$root/train.log"; echo "FAILED train $m $epoch"; continue
      fi
    fi
    if [[ "$epoch" == 50 && ! -s "$root/results.json" ]]; then
      if ! nice -n 8 python -u -m study.fast_eval "$m" --work "$root" >>"$root/eval.log" 2>&1; then
        tail -n 6 "$root/eval.log"; echo "FAILED eval $m"; continue
      fi
    fi
    echo "complete $root $epoch"
  done
done
date -Is;echo "finished $lane"

