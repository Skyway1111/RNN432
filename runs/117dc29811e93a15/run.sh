#!/bin/bash
set -euo pipefail
: "${SCIENCE:?set SCIENCE per swarm/README.md}"
export RUN=117dc29811e93a15 TOPIC=symbolic-suffix
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
D=runs/$RUN
export TMPDIR="$PWD/$D/.tmp" XDG_CACHE_HOME="$PWD/$D/.cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
measure() { /usr/bin/time -a -o "$TMPDIR/meter" -f "$1 %U %S %e %M %x" "${@:2}"; }
replay() { bash "$D/run.sh" "$@"; }
build() {
    local target=$1
    shift
    measure "$target" g++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared "$@" -o "$TMPDIR/$target.so"
}
native() {
    if [[ "$D/cones.cpp" -nt "$TMPDIR/lib.so" || "$D/angles.cpp" -nt "$TMPDIR/lib.so" ]]; then
        build lib -march=native -mprefer-vector-width=512 -fno-math-errno "$D/cones.cpp" "$D/angles.cpp"
    fi
    if [[ "$D/recursive.cpp" -nt "$TMPDIR/rec.so" ]]; then
        build rec -march=native -fno-math-errno "$D/recursive.cpp"
    fi
}
proof() {
    if [[ "$D/certificate.cpp" -nt "$TMPDIR/cert.so" ]]; then
        build cert "$D/certificate.cpp" -lgmpxx -lgmp
    fi
    if [[ "$D/certificate.cpp" -nt "$TMPDIR/high.so" ]]; then
        build high -DPROOF_DEGREE=24 "$D/certificate.cpp" -lgmpxx -lgmp
    fi
}
mode=${1:-quick}
case "$mode" in
    quick)
        native
        proof
        measure quick "$SCIENCE" -u "$D/check.py"
        ;;
    tables)
        replay report
        replay cert summarize 4
        replay cert summarize 8
        replay breakpoint tables
        replay claims audit no
        replay lower score
        replay stress tables
        replay scale tables
        replay wall report
        ;;
    all)
        replay quick
        replay study check
        replay train 4 4 16 16384 0 learners.npy
        replay panel predict 4
        replay panel predict 10
        replay validate v4
        replay validate replay4
        replay validate timed4
        replay validate v10
        replay validate audit10
        replay supplement extra
        replay higher check
        replay higher n3
        replay interface
        replay higher repeat4
        replay higher ahead
        replay stress stress
        replay stress refine
        replay cert check
        replay cert archive 4 0 16
        replay cert archive 8 0 4
        replay breakpoint measure
        replay claims predict
        replay claims certify pilot
        replay claims certify
        replay claims audit
        replay wall
        replay lower pair pilot
        replay lower pair
        replay supplement scale
        replay scale pilot
        replay scale forecast 5
        replay scale forecast 6
        replay scale verify 5
        replay scale verify 6
        replay scale closure
        replay tables
        ;;
    build) native; proof;;
    wall|estimate|interface|study|panel|validate|report|higher|stress|cert|claims|lower|scale|breakpoint|train|supplement)
        native
        if [[ $mode == cert || $mode == claims ]]; then proof; fi
        measure "$mode-${2:-}" "$SCIENCE" -u "$D/$mode.py" "${@:2}"
        ;;
    *) echo "expected quick, tables or all" >&2; exit 2;;
esac
