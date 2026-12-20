#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=d288518e17aa1624 TOPIC=gate-decoder PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
export TMPDIR="$PWD/runs/$RUN"
export XDG_CACHE_HOME="$TMPDIR/cache"
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE="${SCIENCE:-$common/science/bin/python}" RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
mode=${1:-quick}
case "$mode" in
    quick) args=(--smoke) ;;
    verify) args=() ;;
    *) echo 'usage: run.sh [quick|verify]' >&2; exit 1 ;;
esac
"$SCIENCE" "$TMPDIR/study.py" "$mode"
"$SCIENCE" "$TMPDIR/witness.py" verify
"$SCIENCE" "$TMPDIR/audit.py" "${args[@]}"
