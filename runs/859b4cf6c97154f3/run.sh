#!/usr/bin/env bash
set -euo pipefail
: "${SCIENCE:?Use the shared science interpreter}" "${RNN432_DB:?}" "${TOPIC:?}" "${RUN:?}"
[[ $TOPIC == output-credit && $RUN == 859b4cf6c97154f3 ]]
d="runs/$RUN"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache" TMPDIR="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"
science(){ "$SCIENCE" -u "$d/$1.py" "${@:2}"; }
case "${1:-report}" in
    build) bash "$d/build.sh";;
    check) science check;;
    cut|train) science cohort "$@";;
    *) exit 2;;
esac
