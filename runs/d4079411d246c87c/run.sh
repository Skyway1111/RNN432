#!/usr/bin/env bash
# From repository root with the protocol environment. Default is a CPU-only audit.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
d=runs/${RUN:?}
export XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"
cpu() {
    CUDA_VISIBLE_DEVICES='' "$SCIENCE" -u "$d/$1.py" "${@:2}"
}
locked() {
    bash "$d/locked.sh" "$1" "$d/$2.py" "${@:3}"
}
checks() {
    cpu train check
    cpu teacher
    cpu measure check
}
audit() {
    checks
    cpu audit --full
    cpu transfer
    cpu recovery
    cpu report
}
case "${1:-audit}" in
    check) checks ;;
    audit) audit ;;
    report) cpu report ;;
    all)
        checks
        : > "$d/.cache/costs.ms"
        locked pilot train pilot
        for first in 813000 813004 813016 813028 813040 813052; do
            count=12
            if [[ $first == 813000 ]]; then count=4; fi
            locked "train$first" train train "$first" "$count"
            cpu measure score "$first" "$count"
        done
        locked replay train replay 813000 1
        for first in 813000 813016 813032 813048; do
            locked "extra$first" crossover train "$first" 16 16384
            cpu crossover score "$first" 16 16384
        done
        for first in 813000 813016; do
            count=16
            if [[ $first == 813016 ]]; then count=48; fi
            locked "hard$first" crossover hard "$first" "$count" 8192
            cpu crossover score-hard "$first" "$count" 8192
        done
        cpu archive 64 16384 8192
        locked long recovery extend 813000 12
        cpu recovery pack 12
        cpu audit --full
        cpu transfer
        cpu recovery
        cpu report
        ;;
    *) echo 'Choose check, audit, report or all.' >&2; exit 1 ;;
esac
