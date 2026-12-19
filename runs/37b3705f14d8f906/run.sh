#!/usr/bin/env bash
set -eu
here=$(dirname "$0")
run() { "$here/job" "repro-$1" "${@:2}" || { tail -50 "$here/.cache/repro-$1.out"; exit 1; }; }
stage() {
    for i in 0 28 56 84; do
        run "$1-$i" "$here/run.py" "$1" $(seq "$i" "$((i+13))") &
        a=$!
        run "$1-$((i+14))" "$here/run.py" "$1" $(seq "$((i+14))" "$((i+27))") &
        b=$!
        wait "$a"
        wait "$b"
    done
    run "lock-$1" "$here/run.py" lock "$1"
    cat "$here/.cache/repro-lock-$1.out"
}
case "${1:-all}" in
    all)
        run smoke "$here/start.py" smoke
        for step in init prior matched test readout; do stage "$step"; done
        run replay "$here/run.py" replay 0
        run verify "$here/audit.py" 0
        run report "$here/report.py" recount
        cat "$here/.cache/repro-report.out"
        ;;
    audit)
        run smoke "$here/start.py" smoke
        run first "$here/run.py" all 0
        run verify "$here/audit.py" 0
        run report "$here/report.py" audit
        cat "$here/.cache/repro-verify.out" "$here/.cache/repro-report.out"
        ;;
    *) echo 'Use all or audit' >&2; exit 2;;
esac
