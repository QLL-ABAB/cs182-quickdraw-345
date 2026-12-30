set -e
cd "${QD55_ROOT:?Set QD55_ROOT to the course cache directory}"
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
w="${QD55_WORK:?Set QD55_WORK to a fresh experiment directory}"
for ep in 1 8; do
 for mode in age gray; do
  if [ ! -f $w/$mode/test.json ]; then
    python -u $w/qd55_dino.py $mode $ep
  fi
 done
done
