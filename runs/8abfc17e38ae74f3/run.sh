#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
export RUN=8abfc17e38ae74f3 TOPIC=extreme-inhibitor
export RUN_DIR="$PWD/runs/$RUN" TMPDIR="$PWD/runs/$RUN/tmp" XDG_CACHE_HOME="$PWD/runs/$RUN/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$RUN_DIR"/work
measure() {
  local name="$1"
  shift
  /usr/bin/time -a -o "$RUN_DIR/work/meter" -f "$name %U %S %e %M %x" "$SCIENCE" -u "$RUN_DIR/$name.py" "$@"
}
measure "$@"
