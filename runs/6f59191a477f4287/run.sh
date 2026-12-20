#!/usr/bin/env bash
# Replays from the repository root at this experiment's pinned commit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
export RUN=6f59191a477f4287 TOPIC=arc-audit
common=$(git rev-parse --path-format=absolute --git-common-dir)
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export SCIENCE="${SCIENCE:-$common/science/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/rnn432-$RUN"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
run_python() { "$SCIENCE" "$here/$1.py" "${@:2}"; }

action="${1:-check}"
case "$action" in
    pilot)
        run_python rules
        run_python pilot 32 6 1 4 16
        run_python split
        run_python cross 32
        exit 0
        ;;
    check|score|replay|full) ;;
    *) echo "Expected check, score, replay, full or pilot" >&2; exit 2 ;;
esac

if [[ "$action" != "score" ]]; then
    run_python check
    run_python family_check
fi
if [[ "$action" == full ]]; then
    run_python audit smoke
    run_python extras smoke
    run_python control smoke
    run_python crossover smoke
    for i in 32 72 112 152; do run_python audit collect "$i" "$((i+40))"; done
    for i in 32 112; do run_python extras collect "$i" "$((i+80))"; done
    run_python control collect
    run_python crossover collect
    run_python sensitivity smoke
    run_python sensitivity collect
fi
if [[ "$action" == replay || "$action" == full ]]; then
    for i in 32 72 112 152; do run_python audit recheck "$i" "$((i+40))"; done
    for i in 32 112; do run_python extras recheck "$i" "$((i+80))"; done
    run_python control recheck
fi
run_python stats
run_python score
run_python supplement
if [[ "$action" == replay || "$action" == full ]]; then
    run_python crossover recheck
else
    run_python crossover score
fi
if [[ "$action" != full ]]; then run_python sensitivity score; fi
