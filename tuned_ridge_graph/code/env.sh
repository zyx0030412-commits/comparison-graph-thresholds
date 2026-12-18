#!/usr/bin/env bash
set -euo pipefail
export WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT="${ROOT:-$(dirname "$WS")}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
export TMPDIR="$WS/tmp" PIP_CACHE_DIR="$WS/cache/pip" HF_HOME="$WS/cache/hf" MPLCONFIGDIR="$WS/cache/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WS_WORKERS=6
export PATH="$ROOT/venv/bin:$PATH"
cd "$WS"
