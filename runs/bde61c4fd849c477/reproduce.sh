#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")"; pwd)
study_run() { bash "$D/run.sh" "$@"; }
case "${1:-report}" in
    report) study_run summary ;;
    verify)
        study_run crosscheck
        study_run audit panels
        study_run audit endpoint all
        study_run audit replay 0 74
        ;;
    full)
        study_run smoke
        study_run prefix 2 0 80
        study_run forecast 2 0 80
        study_run seal
        study_run suffix 2 0 80
        study_run pack 80 "$D/.tmp/rebuilt.npz"
        study_run compare
        ;;
    *) echo "use report, verify or full" >&2; exit 2 ;;
esac
