#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
R=runs/8912e336ccf5da39
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$R/.cache" RUN_OUT="${RUN_OUT:-$PWD/$R/.cache/replay}"
mkdir -p "$RUN_OUT"
make -s -C "$R"
part=${1:-all}
case "$part" in
    all|forecast)
        "$SCIENCE" "$R/reference.py"
        "$SCIENCE" "$R/choose.py"
        "$SCIENCE" "$R/experiment.py" forecast
        sha256sum "$RUN_OUT/forecast.npz"
        ;;
    reference|score) test -r "$RUN_OUT/forecast.npz" ;;
    *) echo "Expected all, forecast, reference or score" >&2; exit 2 ;;
esac
if [[ $part == all || $part == reference ]]; then
    "$SCIENCE" "$R/experiment.py" reference 0 2 4 &
    pid=$!
    "$SCIENCE" "$R/experiment.py" reference 1 3 5
    wait "$pid"
fi
if [[ $part == all || $part == score ]]; then
    "$SCIENCE" "$R/verify.py" | tee "$RUN_OUT/verify.txt"
    "$SCIENCE" "$R/report.py" | tee "$RUN_OUT/result.txt"
    sha256sum "$RUN_OUT"/{forecast,truth?}.npz
fi
