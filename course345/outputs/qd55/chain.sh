cd "${QD55_ROOT:?Set QD55_ROOT to the course cache directory}"
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
set -e
w="${QD55_WORK:?Set QD55_WORK to a fresh experiment directory}"
if [ ! -f $w/lock.json ]; then python -u $w/qd55_rank.py val; fi
python -u $w/qd55_extract.py test ours_coord ours_convnext ours_r50 vanilla_r50 ours_convnext_zoom ours_r50_zoom
python -u $w/qd55_rank.py test
