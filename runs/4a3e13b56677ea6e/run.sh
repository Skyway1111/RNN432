#!/usr/bin/env bash
# Run at the checkout root with SCIENCE, RNN432_DB and RUN set.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
d=runs/${RUN:?}
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME"
cpu() {
    CUDA_VISIBLE_DEVICES='' "$SCIENCE" "$@"
}
locked() {
    local label=$1 start code=0
    shift
    start=$(date +%s%N)
    flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$@" 2>&1 | tee "$d/.cache/$label.log" || code=$?
    printf '%s %s\n' "$label" "$((($(date +%s%N)-start)/1000000))" | tee -a "$d/.cache/costs.ms"
    return "$code"
}
blocks() {
    for ((first=$1; first<43264; first+=8)); do
        locked "train$first" "$d/train.py" train "$first" 8
    done
}
cycles() {
    for first in 43200 43216 43232 43248; do
        locked "cycle$first" "$d/short_cycle.py" "$first"
    done
    locked short "$d/measure.py" short
}
evidence() {
    cpu "$d/report.py"
    echo
    cat "$d/.cache/audit.log"
    echo
    cpu "$d/forecast.py"
    echo
    echo 'Acquisition logs. Milliseconds include process startup, transfer and synchronization under flock.'
    while read -r label ms; do
        echo "[$label] ${ms}ms"
        cat "$d/.cache/$label.log"
    done < "$d/.cache/costs.ms"
    awk '{s+=$2} END {printf "Total GPU lock time %.3f s (%.3f min)\n", s/1000, s/60000}' "$d/.cache/costs.ms"
}
case "${1:-report}" in
    report) cpu "$d/report.py" ;;
    audit) cpu "$d/audit.py" ;;
    train) blocks "${2:-43200}" ;;
    replay) locked replay "$d/train.py" replay ;;
    stock) locked stock "$d/stock.py" ;;
    cycle) cycles ;;
    shortcut) locked shortcut "$d/shortcut.py" ;;
    score|exact) locked "$1" "$d/measure.py" "$1" ;;
    evidence) evidence > "$d/result.txt" ;;
    all)
        cpu "$d/train.py" init
        cpu "$d/measure.py" check
        cpu "$d/short_cycle.py" check
        : > "$d/.cache/costs.ms"
        locked pilot1 "$d/train.py" pilot
        blocks 43200
        locked replay "$d/train.py" replay
        locked score "$d/measure.py" score
        locked exact "$d/measure.py" exact
        locked stock "$d/stock.py"
        cycles
        locked shortcut "$d/shortcut.py"
        { time -p cpu "$d/audit.py" --pack; } 2>&1 | tee "$d/.cache/audit.log"
        evidence > "$d/result.txt" ;;
    *) echo 'Choose all, report or a named stage.' >&2; exit 1 ;;
esac
