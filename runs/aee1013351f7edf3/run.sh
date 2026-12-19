#!/bin/bash
set -euo pipefail
d="$(dirname "$0")"
export RUN=aee1013351f7edf3 TOPIC=rank-exchange
common="$(git rev-parse --path-format=absolute --git-common-dir)"
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}" SCIENCE="${SCIENCE:-$common/science/bin/python}"
run() { "$d/meter" "$@"; }
case "${1:-audit}" in
  audit)
    run proof proof.py
    run audit audit.py full
    run report report.py
    run patch patch.py audit
    run mirror mirror.py full
    run alternate-report repeat.py audit
    run diagnose diagnose.py
    ;;
  score)
    run repeat score.py repeat
    ;;
  full)
    run smoke smoke.py
    run dry dry.py
    run patch-smoke patch.py smoke
    run mirror-check mirror.py
    run alternate-smoke repeat.py smoke
    run proof proof.py
    run forecast forecast.py 24
    run even fit.py train $(seq 875000 2 875016) &
    left=$!
    run odd fit.py train $(seq 875001 2 875017)
    wait "$left"
    run replay fit.py replay 875000
    run hard hard.py $(seq 875000 875017)
    run alt repeat.py 4
    run predict-patch patch.py freeze 18
    run pack score.py pack 18 18
    run score score.py score
    run audit audit.py full
    run report report.py
    run patch patch.py test
    run mirror mirror.py full
    run alternate-report repeat.py audit
    run diagnose diagnose.py
    ;;
  *) echo "usage: bash $0 [audit|score|full]" >&2; exit 2;;
esac
