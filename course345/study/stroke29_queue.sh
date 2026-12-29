#!/usr/bin/env bash
set -eu
export PATH=/root/miniconda3/envs/sim311/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in "${@}"; do
    case "$arm" in tiny|no_location|no_shape|no_order|mixed) ;; *) exit 2;; esac
    dir=runs/stroke29/$arm
    mkdir -p "$dir"
    (
        exec 9>"$dir/lock"
        flock -n 9 || exit 0
        echo "$BASHPID" >"$dir/pid"
        echo "$arm started $(date -Is)"
        python -u -m study.stroke29_train "$arm" || { echo "Retry $(date -Is)"; sleep 3; python -u -m study.stroke29_train "$arm"; }
        echo "$arm finished $(date -Is)"
    ) >>"$dir/train.log" 2>&1 </dev/null &
done
wait
