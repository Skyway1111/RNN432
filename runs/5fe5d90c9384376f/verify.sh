#!/usr/bin/env bash
set -euo pipefail
export TOPIC=square-persistence RUN=5fe5d90c9384376f
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
folder="runs/$RUN"
export TMPDIR="$PWD/$folder/.cache" XDG_CACHE_HOME="$PWD/$folder/.cache"
mkdir -p "$TMPDIR"
SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
"$SCIENCE" -u "$folder/verify.py" "$@"
