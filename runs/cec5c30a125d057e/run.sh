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
call() { "$SCIENCE" -u "$dir/$1.py" "${@:2}"; }
report() {
    cat "$dir/record.txt"
    call report
    call pressure report
    call window report
    call independent report
    cat "$dir/checks.txt"
}
case "${1:-report}" in
    report) report ;;
    audit)
        call verify check
        call verify 0
        call memory check
        call panel check
        call independent validate
        call independent check
        report ;;
    reproduce)
        call verify
        export RNN432_REPLAY=1
        for ((i=0;i<160;i+=8)); do call trial "$i" "$((i+8))"; done
        call pack check $(seq 0 8 160)
        call memory check
        call panel check
        call stock "$(cat "$dir/stock-count.txt")" check
        call window "$(cat "$dir/window-count.txt")" check
        call independent check
        report ;;
    *) echo 'Use report, audit or reproduce' >&2; exit 2 ;;
esac
