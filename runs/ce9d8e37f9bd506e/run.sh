#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
d="$(dirname "$0")"
case "${1:-check}" in
  check) "$SCIENCE" "$d/check.py" ;;
  forecast|draws) "$SCIENCE" "$d/replay.py" "$@" ;;
  *) "$SCIENCE" "$d/study.py" "$@" ;;
esac
