#!/bin/bash
set -euo pipefail
export RUN=${RUN:-f82d2b974f008f2b} TOPIC=${TOPIC:-sharing-pressure}
[[ $RUN == f82d2b974f008f2b && $TOPIC == sharing-pressure ]]
d=runs/$RUN
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-$common/science/bin/python} RNN432_DB=${RNN432_DB:-$common/rnn432.sqlite3}
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME=$PWD/$d/.cache CUDA_CACHE_PATH=$PWD/$d/.cache/cuda TORCH_HOME=$PWD/$d/.cache/torch
export CUDA_VISIBLE_DEVICES='' CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$d/.cache"
mode=$1
shift
args=("$SCIENCE" -u "$d/$1.py" "${@:2}")
meter=(/usr/bin/time -ao "$d/.cache/times" -f "$mode %e %U %S %M %x $*")
case "$mode" in
  gpu) flock -n "$RNN432_DB.gpu" "${meter[@]}" env -u CUDA_VISIBLE_DEVICES "${args[@]}" ;;
  cpu) "${meter[@]}" "${args[@]}" ;;
  *) exit 1 ;;
esac
