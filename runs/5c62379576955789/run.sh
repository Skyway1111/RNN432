#!/usr/bin/env bash
# Run from checkout root with prior decision-fidelity commit da64757 in the same Git object store.
set -euo pipefail
export RUN=5c62379576955789 TOPIC=third-input PYTHONPATH=. CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d="runs/$RUN"
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCH_HOME="$PWD/$d/.cache/torch"
mkdir -p "$XDG_CACHE_HOME"
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
science_stage() {
    local script="$1"
    shift
    echo "=== $script $*"
    /usr/bin/time -f 'cost user=%U sys=%S wall=%e maxrssKiB=%M exit=%x' "$SCIENCE" -u "$d/$script.py" "$@"
}
case "${1:-all}" in
    all) science_stage audit
         science_stage train
         science_stage lesson | tee "$XDG_CACHE_HOME/lesson.log"
         for stage in cubes transfer choice parity feasible lift overlap signs after forecast panels; do science_stage "$stage"; done
         science_stage tilt "$XDG_CACHE_HOME/lesson.log"
         science_stage audit held ;;
    check) science_stage audit ;;
    train|lesson|cubes|transfer|choice|parity|audit|tilt|feasible|lift|overlap|signs|after|forecast|panels|verify) science_stage "$@" ;;
    *) exit 2 ;;
esac
