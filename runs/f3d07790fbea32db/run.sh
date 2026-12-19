#!/usr/bin/env bash
# Run from the checkout root. Logs go to stdout. Scratch fits are private.
set -euo pipefail
D="runs/f3d07790fbea32db"
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$D/.cache" TORCH_HOME="$PWD/$D/.cache/torch"
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
function science_run() {
  local script="$1"
  shift
  echo "=== $script $*"
  /usr/bin/time -f 'cost user=%U sys=%S wall=%e maxrssKiB=%M exit=%x' "$SCIENCE" -u "$D/$script.py" "$@"
}
science_run check
science_run fit dev
science_run evaluate dev
science_run train dev
for name in diagnostics audit trades boxes controls challenge replicate fixed slots; do science_run "$name" dev; done
if [[ ${1:-} == check ]]; then exit 0; fi
science_run train {0..15}
science_run fit archive
science_run evaluate archive
science_run fit fresh
science_run evaluate fresh
science_run audit archive
science_run audit fresh
science_run diagnostics archive
science_run diagnostics families
science_run boxes archive
science_run controls projection
science_run fit size
science_run controls curve
science_run controls sparse
science_run fit cross
science_run controls cross
science_run trades 262144
science_run challenge response
science_run challenge calibrate
science_run replicate census
science_run fixed main
science_run replicate P
science_run replicate T
science_run replicate second
science_run cost
science_run slots main
science_run pool
