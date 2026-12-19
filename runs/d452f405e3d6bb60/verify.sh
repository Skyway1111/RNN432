#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=runs/d452f405e3d6bb60
mkdir -p "$D/.cache"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/$D/.cache" TMPDIR="$PWD/$D/.cache"
"$SCIENCE" "$D/verify.py"
"$SCIENCE" "$D/pressure.py"
"$SCIENCE" "$D/report.py"
"$SCIENCE" "$D/native.py" evaluate
"$SCIENCE" "$D/monitor.py"
"$SCIENCE" "$D/diagnose.py"
"$SCIENCE" "$D/link_report.py"
