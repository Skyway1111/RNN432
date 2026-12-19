#!/usr/bin/env bash
set -euo pipefail
d="runs/${RUN:?}"
test -s "$d/.cache/frozen.npz"
test -s "$d/.cache/risk.npz"
n=384
for start in 0 96 192 288; do
    stop=$((start+96))
    for stream in A B; do
        arms=NEWPRG
        if [[ "$stream" == A ]]; then arms+=OI; fi
        id=late$stream$start
        bash "$d/job.sh" gpu "$id" acquire held "$start" "$stop" late "$stream" "$arms" >/dev/null
        tail -2 "$d/.cache/$id.log"
        tail -1 "$d/.cache/gpu.ms"
    done
done
test "$(find "$d/.cache" -name 'held-????-?2.npz' | wc -l)" -eq "$((n/4))"
