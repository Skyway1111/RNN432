#!/usr/bin/env bash
set -eu
here=$(dirname "$0")
run() { "$here/job" "repro-$1" "${@:2}" || { tail -50 "$here/.cache/repro-$1.out"; exit 1; }; }
stage() {
    local runner=$1 label=$2 i a b fail
    for i in 0 28 56 84; do
        run "$runner-$label-$i" "$here/$runner.py" "$label" $(seq "$i" "$((i+13))") &
        a=$!
        run "$runner-$label-$((i+14))" "$here/$runner.py" "$label" $(seq "$((i+14))" "$((i+27))") &
        b=$!
        fail=0
        wait "$a" || fail=1
        wait "$b" || fail=1
        [ "$fail" = 0 ] || exit 1
    done
    run "lock-$runner-$label" "$here/$runner.py" lock "${@:3}"
    cat "$here/.cache/repro-lock-$runner-$label.out"
}
run smoke "$here/start.py" smoke
case "${1:-all}" in
    all)
        for step in init prior matched; do stage run "$step" "$step"; done
        stage extra forecast matchnorm
        stage cross forecast crossPred
        for step in test readout; do stage run "$step" "$step"; done
        stage extra test balanced repeat
        stage cross test crossObs
        for first in 0 12 24 36; do
            run "terminal-$first" "$here/terminal.py" $(seq "$first" "$((first+5))") &
            a=$!
            run "terminal-$((first+6))" "$here/terminal.py" $(seq "$((first+6))" "$((first+11))") &
            b=$!
            wait "$a"
            wait "$b"
        done
        run lock-terminal "$here/base.py" 48 terminal
        diff -u <(grep "^locked " "$here/result.txt" | LC_ALL=C sort -u) \
            <(grep -h "^locked " "$here"/.cache/repro-lock-*.out | LC_ALL=C sort -u)
        run replay "$here/run.py" replay 0
        mode=recount
        ;;
    audit)
        run first "$here/run.py" all 0
        run norm "$here/extra.py" forecast 0
        run late "$here/extra.py" test 0
        run terminal "$here/terminal.py" 0
        run cross-first "$here/cross.py" first 0
        mode=audit
        ;;
    *) echo 'Use all or audit' >&2; exit 2;;
esac
run verify "$here/audit.py" 0
run secondary "$here/verify.py" both 0
run report "$here/report.py" "$mode"
run extra "$here/extra.py" "$mode"
run last "$here/terminal.py" "$mode"
run endpoint "$here/endpoint.py" "$mode"
run cross "$here/cross.py" "$mode"
run cross-check "$here/cross_check.py" 0
run coupling "$here/coupling.py" "$mode"
if [ "$mode" = recount ]; then
    run terminal-columns "$here/last_check.py" $(seq 0 47)
    run parameter-basis "$here/verify.py" all $(seq 0 111)
    run recount "$here/recount.py" "$here/.cache/repro-report.out" "$here/.cache/repro-extra.out" "$here/.cache/repro-last.out"
    run diagnostics "$here/diagnose.py"
    run tails "$here/extreme.py" 76 57
    run saturation "$here/saturation.py"
    run saturation-check "$here/finite_check.py" "$here/.cache/repro-saturation.out"
    cat "$here/.cache/repro-recount.out"
fi
cat "$here/.cache/repro-verify.out" "$here/.cache/repro-secondary.out" \
    "$here/.cache/repro-report.out" "$here/.cache/repro-extra.out" "$here/.cache/repro-last.out" "$here/.cache/repro-endpoint.out" \
    "$here/.cache/repro-cross.out" "$here/.cache/repro-cross-check.out" "$here/.cache/repro-coupling.out"
