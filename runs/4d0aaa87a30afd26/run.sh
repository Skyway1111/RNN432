#!/usr/bin/env bash
# From the checkout root. Pass "saved" to reuse the per-base arrays.
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
d=$(dirname "$0")
if [[ ${1-} != saved ]]; then
    for m in trial position motion bend patch verify; do "$SCIENCE" "$d/$m.py" --check >&2; done
    "$SCIENCE" "$d/report.py" --check >/dev/null
    for b in {0..5}; do "$SCIENCE" "$d/trial.py" "$b" >&2; done
    for b in {0..5}; do
        "$SCIENCE" "$d/position.py" "$b" >&2
        "$SCIENCE" "$d/motion.py" "$b" >&2
        "$SCIENCE" "$d/bend.py" "$b" >&2
        "$SCIENCE" "$d/patch.py" "$b" >&2
    done
fi
"$SCIENCE" "$d/report.py"
"$SCIENCE" "$d/bias.py"
"$SCIENCE" "$d/position.py" --report
"$SCIENCE" "$d/motion.py" --report
"$SCIENCE" "$d/bend.py" --report
"$SCIENCE" "$d/verify.py"
"$SCIENCE" "$d/witness.py"
"$SCIENCE" "$d/patch.py" --report
"$SCIENCE" "$d/patch_check.py"
