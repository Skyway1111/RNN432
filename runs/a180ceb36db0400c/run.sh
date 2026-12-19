#!/usr/bin/env bash
# Run from the checkout root. Redirect stdout to capture the evidence.
set -euo pipefail
d=$(dirname "$0")
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCH_HOME="$PWD/$d/.cache/torch"
mkdir -p "$d/.cache"
printf '*\n' > "$d/.cache/.gitignore"
measure_stage() {
    local file=$1
    shift
    printf '\n=== %s %s ===\n' "$file" "$*"
    /usr/bin/time -f 'wall=%e user=%U sys=%S maxkb=%M' "$SCIENCE" -u "$d/$file.py" "$@"
}
measure_stage preflight
measure_stage grids s0 s1
measure_stage forecast
measure_stage grids s2 s3 s4 example
measure_stage three
measure_stage finite 10 3
measure_stage energy 10 3 | tee "$d/.cache/08-energy.txt"
measure_stage evaluate 10 3
measure_stage orders 9 33 s2 s3 s4 example
measure_stage replay s2 s3 s4 example
measure_stage controls s2 s3 s4 example
measure_stage tails 262144
measure_stage gauges
measure_stage gauges 73 11 s2 s3 s4 example
measure_stage orders 8 49 s2 s3 s4 example
measure_stage last
measure_stage repeat
measure_stage proportion 8192
