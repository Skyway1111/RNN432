#!/bin/bash
# Run from the repository root. Only "all" uses CUDA.
set -euo pipefail
export RUN=f82d2b974f008f2b TOPIC=sharing-pressure SHORT=0
d=runs/$RUN
mkdir -p "$d/.cache"
cpu() { bash "$d/job.sh" cpu "$@"; }
gpu() { bash "$d/job.sh" gpu "$@"; }
size() {
    if [[ $1 = short ]]; then export SHORT=1; width=16; else export SHORT=0; width=$1; fi
}
report() {
    export SHORT=0
    (cd "$d" && sha256sum --check --quiet artifacts.sha256)
    local out="$d/.cache/report-$$.txt"
    { cpu report; cpu diagnostics; } > "$out"
    sed -n '/^RNN432 sharing-pressure f82d2b974f008f2b | #2116/,$p' "$d/result.txt" | cmp - "$out"
    cat "$out"
}
audit() {
    report
    for k in 16 4 short; do
        size "$k"
        cpu replay "$width"
        cpu recount "$width" 192 0 1
    done
    export SHORT=0
    cpu verify 192
}
all() {
    gpu devpanel
    for k in 16 4 short; do
        size "$k"
        gpu check "$width"
        gpu acquire cut "$width"
        gpu acquire pred "$width"
    done
    (cd "$d/.cache" && sha256sum --check --quiet ../forecasts.sha256)
    for k in 16 4 short; do
        size "$k"
        for i in 0 64 128; do gpu acquire live "$width" "$i"; done
        gpu stationary "$width"
        gpu grade score "$width"
        cpu grade merge "$width"
        gpu transfer "$width" check
        gpu transfer "$width"
    done
    export SHORT=0
    gpu extra
    gpu window 192
    gpu lag check
    gpu lag
    cpu verify pack
    audit
}
case "${1:-report}" in
    report|audit|all) "${1:-report}" ;;
    *) echo 'usage: run.sh [report|audit|all]' >&2; exit 2 ;;
esac
