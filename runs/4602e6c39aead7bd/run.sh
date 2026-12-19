#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$0")
export PYTHONPATH=".:${R}:${R}/.cache/old" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export RUN_OUT="${RUN_OUT:-$R/.cache/replay}"
mkdir -p "$RUN_OUT" "$R/.cache/home"
export XDG_CACHE_HOME="$PWD/$R/.cache/home"
bash "$R/prepare.sh"
if [[ "${1:-}" == smoke ]]; then
    export DEV_ONLY=1 RUN_OUT="$R/.cache/smoke"
else
    unset DEV_ONLY
    "$SCIENCE" "$R/select_rule.py"
fi
mkdir -p "$RUN_OUT"
for B in 900000 1800000 3600000 7200000; do
    for m in flow iid; do "$SCIENCE" "$R/startup.py" "$m" "$B"; done
done
"$SCIENCE" "$R/predict.py" main high conditional
sha256sum "$RUN_OUT"/{forecast,high,conditional}.npz
"$SCIENCE" "$R/timing.py"
sha256sum "$RUN_OUT/timing.npz"
for b in 0 2 4; do
    "$SCIENCE" "$R/observe.py" "$b" &
    worker=$!
    "$SCIENCE" "$R/observe.py" "$((b+1))"
    wait "$worker"
done
"$SCIENCE" "$R/individual.py" measure
"$SCIENCE" "$R/precision.py"
"$SCIENCE" "$R/audit.py"
"$SCIENCE" "$R/score.py"
"$SCIENCE" "$R/correction.py"
"$SCIENCE" "$R/policy_time.py" measure
"$SCIENCE" "$R/terminal.py" measure
"$SCIENCE" "$R/verify.py"
