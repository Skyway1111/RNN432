#!/usr/bin/env bash
set -euo pipefail
d="runs/${RUN:?}"
branch=$1 start=$2 end=$3
test "$((start%8))" -eq 0
test "$((end%8))" -eq 0
test -f "$d/.cache/held-$(printf '%04d' $((end-8)))-${branch}2.npz"
job() {
    local id="$1$branch$start"
    shift
    bash "$d/job.sh" cpu "$id" "$@" >/dev/null
    tail -1 "$d/.cache/$id.log"
}
job score study held "$start" "$end" "${branch}2"
job causal causal held "$start" "$end" "$branch"
if [[ $branch == A ]]; then
    job leader leaders held "$start" "$end"
    job wheel wheel held wheel "$start" "$end"
    if (( start < 128 )); then
        job time wheel held time "$start" "$((end<128?end:128))"
    fi
fi
