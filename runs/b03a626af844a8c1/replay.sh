#!/bin/bash
set -euo pipefail
d=runs/b03a626af844a8c1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
case "${1:-verify}" in
    verify) exec "$SCIENCE" "$d/report.py" ;;
    full)
        : "${RNN432_DB:?use the shared DB path for GPU locking}"
        bash "$d/run.sh" probe
        bash "$d/run.sh" draws
        bash "$d/run.sh" panel quick
        bash "$d/run.sh" panel main 0 1
        bash "$d/run.sh" study pilot
        bash "$d/run.sh" study local
        bash "$d/run.sh" panel main 1 3
        bash "$d/run.sh" panel main 3 10
        bash "$d/run.sh" precision
        bash "$d/run.sh" panel main 10 16
        bash "$d/run.sh" study cohort
        bash "$d/run.sh" study cross
        bash "$d/run.sh" study inversion
        CUBLAS_WORKSPACE_CONFIG=:4096:8 bash "$d/run.sh" study official
        bash "$d/run.sh" precision repeat
        bash "$d/run.sh" study release
        bash "$d/run.sh" zeros
        "$SCIENCE" "$d/report.py" pack
        exec bash "$d/run.sh" spot ;;
    *) exit 2 ;;
esac
