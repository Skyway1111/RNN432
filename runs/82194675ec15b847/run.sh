#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export TOPIC=revision-audit RUN=82194675ec15b847
d="runs/$RUN"
common="$(git rev-parse --path-format=absolute --git-common-dir)"
export SCIENCE="${SCIENCE:-$common/science/bin/python}" RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/$d/.cache" XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$TMPDIR"
case "${1:-all}" in
  all)
    "$SCIENCE" "$d/independent.py" check
    for group in A B; do
      for source in audit independent conditional decisions sensitivity transitions directions; do
        "$SCIENCE" -u "$d/$source.py" "$group"
      done
    done
    ;;
  report) ;;
  *) echo "usage: $0 [all|report]" >&2; exit 2 ;;
esac
"$SCIENCE" "$d/report.py"
