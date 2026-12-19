#!/usr/bin/env bash
# From repo root, using the protocol SCIENCE. No ledger writes.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
job=$root/job
pair() {
    local low=$1 high=$2 mid a b rc=0
    shift 2
    mid=$(( (low+high)/2 ))
    "$job" run.py "$low" "$mid" "$@" & a=$!
    "$job" run.py "$mid" "$high" "$@" & b=$!
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    return "$rc"
}
truth=(trial score sparse account anchor repeat repScore count)
case "${1:-audit}" in
    report) "$job" report.py ;;
    audit)
        "$job" start.py
        "$job" archive.py restore
        "$job" run.py 0 1 mask cut pred sites tangent "${truth[@]}"
        "$job" archive.py 0
        "$job" verify.py 0
        "$job" report.py
        ;;
    all)
        "$job" start.py
        pair -16 0 mask cut pred trial score
        "$job" develop.py
        pair 0 128 mask
        "$job" base.py 128 fork mask
        pair 0 128 cut pred sites tangent
        "$job" base.py 128 cut pred sites tangent
        pair 0 128 "${truth[@]}"
        "$job" archive.py collect
        "$job" verify.py 0
        "$job" report.py
        ;;
    *) echo "use audit, report or all" >&2; exit 1 ;;
esac
