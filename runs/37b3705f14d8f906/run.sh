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
        for step in test readout; do stage run "$step" "$step"; done
        stage extra test balanced repeat
        run replay "$here/run.py" replay 0
        mode=recount
        ;;
    audit)
        run first "$here/run.py" all 0
        run norm "$here/extra.py" forecast 0
        run late "$here/extra.py" test 0
        mode=audit
        ;;
    *) echo 'Use all or audit' >&2; exit 2;;
esac
run verify "$here/audit.py" 0
run report "$here/report.py" "$mode"
run extra "$here/extra.py" "$mode"
cat "$here/.cache/repro-verify.out" "$here/.cache/repro-report.out" "$here/.cache/repro-extra.out"
