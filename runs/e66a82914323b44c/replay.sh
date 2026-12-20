#!/usr/bin/env bash
set -euo pipefail
dir="$(dirname "$0")"
run_stage() { bash "$dir/run.sh" "$@"; }
(cd "$dir" && sha256sum -c SHA256SUMS)
case "${1:-audit}" in
    audit) ;;
    full)
        run_stage check
        run_stage smoke
        run_stage dev
        for panel in ordinary transfer; do
            run_stage "$panel" 0
            run_stage "$panel" 1
            run_stage pack "$panel"
        done ;;
    *) exit 2 ;;
esac
run_stage audit ordinary transfer
