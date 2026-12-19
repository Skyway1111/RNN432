#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
d=runs/f69df4cd328a78c0
"$SCIENCE" "$d/checks.py"
for b in 0 1 2 3 4 5; do
    "$SCIENCE" "$d/trial.py" "$b"
done
"$SCIENCE" "$d/report.py"
"$SCIENCE" "$d/verify.py"
