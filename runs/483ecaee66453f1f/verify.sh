#!/usr/bin/env bash
set -euo pipefail
export TOPIC=repeat-crossing RUN=483ecaee66453f1f
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
F="runs/$RUN"
export TMPDIR="$PWD/$F/.cache" XDG_CACHE_HOME="$PWD/$F/.cache"
mkdir -p "$TMPDIR" "$F/work"
if [[ -z ${SCIENCE:-} ]]; then
    SCIENCE="$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"
fi
"$SCIENCE" "$F/check.py" --full
"$SCIENCE" "$F/audit.py"
"$SCIENCE" "$F/report.py"
"$SCIENCE" "$F/memory_report.py"
"$SCIENCE" "$F/clock_grid.py" report
"$SCIENCE" "$F/budget.py" report
"$SCIENCE" "$F/follow.py"
"$SCIENCE" "$F/throughput.py"
"$SCIENCE" "$F/episodes.py" report
"$SCIENCE" "$F/fork.py" report
