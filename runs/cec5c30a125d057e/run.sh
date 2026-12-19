#!/usr/bin/env bash
set -euo pipefail
: "${RNN432_DB:?}" "${SCIENCE:?}" "${TOPIC:?}" "${RUN:?}"
cd "$(dirname "$0")/../.."
dir="runs/$RUN"
[[ "$TOPIC" == feedback-rebound && "$RUN" == cec5c30a125d057e ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/$dir/.cache"
export TMPDIR="$XDG_CACHE_HOME" TORCH_HOME="$XDG_CACHE_HOME/torch"
mkdir -p "$TMPDIR"
bash "$dir/build.sh"
run_study() { "$SCIENCE" -u "$dir/$1.py" "${@:2}"; }
show_report() {
    cat "$dir/record.txt"
    run_study report
    run_study pressure report
    run_study window report
    run_study speed report
    run_study block report
    run_study independent report
    cat "$dir/checks.txt"
}
case "${1:-report}" in
    report) show_report ;;
    audit)
        run_study verify check
        run_study verify 0
        run_study memory sample
        run_study panel check
        run_study independent validate
        run_study independent check
        show_report ;;
    reproduce)
        run_study verify
        export RNN432_REPLAY=1
        for ((i=0;i<160;i+=8)); do run_study trial "$i" "$((i+8))"; done
        run_study pack check $(seq 0 8 160)
        run_study memory check
        run_study panel check
        run_study stock "$(cat "$dir/stock-count.txt")" check
        run_study window "$(cat "$dir/window-count.txt")" check
        run_study speed check
        run_study block 160 check
        run_study independent check
        show_report ;;
    *) echo 'Use report, audit or reproduce' >&2; exit 2 ;;
esac
