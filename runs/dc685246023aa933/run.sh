#!/usr/bin/env bash
# From the checkout, with the shared science interpreter.
set -euo pipefail
here=$(dirname "$0")
mode=${1:-full}
[[ $mode == quick || $mode == full ]] || { echo "usage: bash $0 [quick|full]"; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export SCIENCE=${SCIENCE:-"$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"}
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR="$work" XDG_CACHE_HOME="$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
g++ -std=c++17 -O3 -march=native -fPIC -shared -Wall -Wextra -ffp-contract=off \
    "$here/intervals.cpp" -o "$work/intervals.so"
if [[ $mode == full ]]; then
    for phase in held repeat; do
        "$SCIENCE" "$here/design.py" "$phase"
    done
    for phase in held repeat; do
        for stage in study report tangents factorial stress audit; do
            "$SCIENCE" "$here/$stage.py" "$phase"
        done
    done
    "$SCIENCE" "$here/exact.py" held
fi
"$SCIENCE" "$here/archive.py" "$mode"
