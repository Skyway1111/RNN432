#!/bin/bash
set -euo pipefail
export RUN=27ae0fb8d3d3eb3f TOPIC=threshold-origin
dir=runs/$RUN
common=$(git rev-parse --path-format=absolute --git-common-dir)
export RNN432_DB=${RNN432_DB:-$common/rnn432.sqlite3} SCIENCE=${SCIENCE:-$common/science/bin/python}
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME=$PWD/$dir/.cache TORCH_HOME=$PWD/$dir/.cache/torch CUDA_CACHE_PATH=$PWD/$dir/.cache/cuda TRITON_CACHE_DIR=$PWD/$dir/.cache/triton CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$XDG_CACHE_HOME"
mode=$1
shift
meter=(/usr/bin/time -a -o "$dir/.cache/times" -f "$mode %e %U %S %M %x $*")
cmd=("$SCIENCE" -u "$dir/$1.py" "${@:2}")
case $mode in
  gpu) flock -n "$RNN432_DB.gpu" "${meter[@]}" "${cmd[@]}" ;;
  cpu) CUDA_VISIBLE_DEVICES='' "${meter[@]}" "${cmd[@]}" ;;
  *) exit 1 ;;
esac
