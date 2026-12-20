#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=runs/27ae0fb8d3d3eb3f
mkdir -p "$d/.cache"
gpu() { bash "$d/job.sh" gpu "$@"; }
cpu() { bash "$d/job.sh" cpu "$@"; }

report() {
    cpu report >"$d/.cache/report"
    sed -n '/^REGISTERED BOUNDS$/,$p' "$d/result.txt" | cmp - "$d/.cache/report"
    cpu figure
    cat "$d/.cache/report"
}

case ${1:-report} in
    report) report; exit ;;
    all)
        gpu train pilot
        gpu dev 4
        gpu stock
        gpu train prefix
        cpu panel 0 1 2
        gpu score pilot
        for r in 0 1; do
            for age in 65536 16384 8192; do gpu train live "$age" "$r"; done
            gpu score "$r" 65536 16384 8192
        done
        gpu cross pilot
        gpu cross 65536/0 65536/1 16384/0
        gpu newstarts
        cpu second 65536 16384
        gpu feedback audit
        gpu feedback run 65536/0 65536/1 16384/0
        gpu grade pilot
        gpu grade run 65536/0 65536/1 16384/0
        gpu sources
        cpu renew pilot
        cpu renew all
        gpu retime pilot
        gpu retime run
        gpu laststarts
        cpu redirect pilot
        cpu redirect run
        ;;
    audit) ;;
    *) echo 'Use report, all or audit' >&2; exit 2 ;;
esac

cpu pack
for r in 0 1; do
    cpu recount "$r" 64
    cpu independent 64 "$r"
done
cpu recount_renew 64
cpu recount_redirect 64
report
