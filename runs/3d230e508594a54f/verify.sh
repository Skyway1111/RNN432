#!/bin/bash
set -euo pipefail
: "${SCIENCE:?Set SCIENCE to the protocol interpreter}"
d=runs/3d230e508594a54f
mkdir -p "$d/.cache"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TMPDIR="$PWD/$d/.cache"
"$SCIENCE" "$d/verify.py" 2
"$SCIENCE" "$d/report_redraw.py" 2
"$SCIENCE" "$d/report_pulse.py"
"$SCIENCE" "$d/choices.py"
"$SCIENCE" "$d/specificity.py"
"$SCIENCE" "$d/short.py"
"$SCIENCE" "$d/stability.py"
"$SCIENCE" "$d/null.py"
