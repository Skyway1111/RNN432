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
extra=(precision decisions pulse repSparse)
case "${1:-audit}" in
    report) ;;
    audit)
        "$job" start.py
        "$job" archive.py restore
        "$job" run.py 0 1 mask cut pred sites tangent lesson "${truth[@]}" "${extra[@]}"
        "$job" archive.py 0
        "$job" confirm.py audit
        "$job" scalar.py audit
        "$job" balanced.py 0 1
        "$job" balanced.py audit
        "$job" check_balanced.py
        "$job" orthogonal.py 0 1
        "$job" orthogonal.py audit
        "$job" verify.py 0
        "$job" check_mechanism.py 0
        "$job" check_bounds.py
        ;;
    all)
        "$job" start.py
        pair -16 0 mask cut pred trial score
        "$job" develop.py
        pair 0 128 mask
        "$job" base.py 128 fork mask
        pair 0 128 cut pred sites tangent lesson
        "$job" base.py 128 cut pred sites tangent lesson
        pair 0 128 "${truth[@]}"
        pair 0 128 "${extra[@]}"
        "$job" balanced.py 0 128
        "$job" orthogonal.py 0 128
        "$job" archive.py collect
        for check in pulse decisions confirm scalar balanced orthogonal; do "$job" "$check.py" collect >/dev/null; done
        "$job" verify.py 0 27 96 116 16 41
        "$job" check_mechanism.py 0 27 96 116 16 41
        "$job" rounding.py 41 87 25
        "$job" check_balanced.py 0 128
        "$job" check_bounds.py
        ;;
    *) echo "use audit, report or all" >&2; exit 1 ;;
esac
for check in report pulse decisions confirm scalar diagnostic balanced orthogonal; do "$job" "$check.py"; done
