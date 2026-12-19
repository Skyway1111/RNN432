#!/usr/bin/env bash
set -eu
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=$(dirname "$0")
"$SCIENCE" "$d/replay.py"
"$SCIENCE" "$d/report.py"
for script in pressure gauge events duration; do
    "$SCIENCE" "$d/$script.py" report
done
for script in diagnose choices transfers windows overlap; do
    "$SCIENCE" "$d/$script.py"
done
