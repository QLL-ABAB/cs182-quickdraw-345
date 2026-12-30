set -e
cd "${QD55_ROOT:?Set QD55_ROOT to the course cache directory}"
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
w="${QD55_WORK:?Set QD55_WORK to a fresh experiment directory}"
for mode in base age both; do
 case $mode in
 base) src=base_test.npz;;
 age) src=age/test.json;;
 both) src=gray/test.json;;
 esac
 for i in $(seq 1 1440);do
  if [ -s "$w/$src" ];then break;fi
  sleep 30
 done
 test -s "$w/$src"
 sleep 2
 python -u $w/qd55_mix.py "$mode"
done
