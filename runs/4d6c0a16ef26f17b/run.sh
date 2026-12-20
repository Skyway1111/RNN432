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
case "${1:-report}" in
    quick)
        meter independent
        meter checks small
        meter blind quick
        meter score quick
        meter ratecheck quick
        ;;
    verify)
        meter independent
        meter checks small
        meter blind replay
        meter score verify
        meter ratecheck verify
        meter coverage verify
        meter checks invariance
        ;;
    retrain)
        for j in 0 10 20 30 40 50; do meter train "$j" 10 0; done
        meter train 0 2 1
        meter checks weights
        ;;
    report)
        meter report
        meter coverage report
        ;;
    *) meter "$@";;
esac
