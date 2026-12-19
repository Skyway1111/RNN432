#!/usr/bin/env bash
# From the checkout root. Only 'all' requires a leased GPU.
set -euo pipefail
: "${SCIENCE:?}" "${RNN432_DB:?}"
export TOPIC=${TOPIC:-confidence-growth} RUN=${RUN:-87ade40f5dc6b13e}
d=runs/$RUN
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"
cpu() {
    CUDA_VISIBLE_DEVICES='' "$SCIENCE" -u "$d/$1.py" "${@:2}"
}
gpu() {
    DRIVER=$1 bash "$d/locked.sh" "${@:2}"
}
check() {
    cpu train check
    cpu forecast check
    cpu score check
    cpu split check
    cpu rates check
    cpu switch check
}
report() {
    cpu archive
    cpu report
    cpu readout
    cpu release report
    cpu risk report
    cpu risk parts
    cpu split report
    cpu rates report
    cpu switch report
    cpu replicate report
    cpu orders report
}
acquire() {
    check
    cpu forecast predict
    gpu train pilot pilot
    for first in 828000 828004 828016 828032 828048 828064; do
        count=16
        if ((first==828000)); then count=4; fi
        if ((first==828004)); then count=12; fi
        gpu train "train$first" train "$first" "$count"
        cpu score score "$first" "$count" | tee "$d/.cache/score$first.log"
    done
    gpu train replay replay 828000 1
    cpu archive 80
    cpu orders 828000 80
    cpu orders pack
    cpu release pilot
    cpu release 828016 64 | tee "$d/.cache/extension-all.log"
    cpu release pack
    cpu risk pilot
    cpu risk build
    cpu risk split-pilot
    cpu risk split
    cpu readout build
    cpu replicate pilot
    cpu replicate 828016 16 | tee "$d/.cache/cpu-all.log"
    cpu replicate pack
    gpu split splitpilot pilot
    gpu split splitall train 828000 80
    cpu split pack 80
    gpu rates ratespilot pilot
    gpu rates ratesall train 828016 64 8192
    cpu rates pack 64
    gpu switch switchpilot pilot
    gpu switch switchall train 828000 80
    cpu switch pack 80
}
case "${1:-audit}" in
    check) check ;;
    report) report ;;
    audit) check; cpu audit; report ;;
    full) check; cpu audit full; report ;;
    all) acquire; cpu audit full; report ;;
    *) echo 'Choose check, report, audit, full or all' >&2; exit 1 ;;
esac
