#!/usr/bin/env bash
# Run from the repository root, with SCIENCE set to the shared interpreter.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
here=$(dirname "$0")
export XDG_CACHE_HOME="$PWD/$here/.cache"
echo 'Primary source freeze'
sha256sum "$here"/{bound,cases,checks,edits,run}.py | sha256sum
for experiment in run stress distance forecast entropy decisions rays; do
    echo "=== $experiment ==="
    /usr/bin/time -f 'RUN COST user=%U sys=%S wall=%e peak=%MKiB' \
        "$SCIENCE" -u "$here/$experiment.py" 2>&1 | sed 's/[[:blank:]]*$//'
done
