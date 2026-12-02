set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p tmp results
python code/d_predict.py
python code/d_lp.py run --workers "${1:-1}"
python code/direct_check.py
python code/d_marginal.py
python code/d_summary.py
python code/figure.py
