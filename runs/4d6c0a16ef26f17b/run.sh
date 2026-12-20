#!/usr/bin/env bash
set -euo pipefail
export TOPIC=branch-transfer RUN=4d6c0a16ef26f17b
export SCIENCE=${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
D="$PWD/runs/$RUN"
export XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp" TORCH_HOME="$D/torch"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$TORCH_HOME"
meter() {
    /usr/bin/time -a -o "$D/tmp/cost" -f "%U %S %e %M $*" "$SCIENCE" -u "$D/$1.py" "${@:2}"
}
meter "$@"
