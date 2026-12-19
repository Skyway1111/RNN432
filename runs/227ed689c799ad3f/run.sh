#!/usr/bin/env bash
# Replay into a private scratch directory. No tracked outputs are overwritten.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=227ed689c799ad3f TOPIC=triangle-area
BASE="$PWD/runs/$RUN"
common="$(git rev-parse --path-format=absolute --git-common-dir)"
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export SCIENCE="${SCIENCE:-$common/science/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=".:${BASE}:${BASE}/tmp/gap:${BASE}/tmp/rank" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$BASE/tmp" XDG_CACHE_HOME="$BASE/tmp"
mkdir -p "$TMPDIR"
bash "$BASE/prepare.sh"
function science_run() {
  local name="$1"
  shift
  "$SCIENCE" "$BASE/$name.py" "$@"
}
function evaluate_panel() {
  local bases=("$@")
  mkdir -p "$RUN_OUT"
  science_run timing cold "${bases[@]}"
  science_run predict both "${bases[@]}"
  science_run compare "${bases[@]}"
  science_run replicate predict "${bases[@]}"
  science_run split "${bases[@]}"
  science_run change predict "${bases[@]}"
  science_run observe both "${bases[@]}"
  science_run conditional "${bases[@]}"
  science_run crossings "${bases[@]}" score
  science_run replicate observe "${bases[@]}"
  science_run change observe "${bases[@]}"
  science_run change_score
  science_run split_result "${bases[@]}" score
  science_run tail_check "${bases[@]}" score
  science_run score
  science_run timing_checks
  science_run discrete_time
  science_run verify
  science_run precision
  science_run focus
}
case "${1:-full}" in
  score)
    export RUN_OUT="$BASE/tmp/rescore"
    unset AREA_DEV
    mkdir -p "$RUN_OUT"
    cp "$BASE"/*.npz "$RUN_OUT/"
    science_run tail_check score
    science_run crossings score
    science_run split_result score
    science_run change_score
    science_run score
    science_run timing_checks
    science_run discrete_time
    science_run verify
    science_run precision
    science_run focus
    ;;
  api) science_run verify api ;;
  search)
    science_run select_rule smoke
    science_run select_rule 0 1 2 3 4 5 6 7
    science_run select_rule select
    ;;
  smoke|full)
    science_run audit 4
    science_run integrity
    export RUN_OUT="$BASE/tmp/smoke" AREA_DEV=1
    evaluate_panel 0 1 2 3 4 5
    if [[ "${1:-full}" == full ]]; then
      export RUN_OUT="$BASE/tmp/replay"
      unset AREA_DEV
      evaluate_panel 0 1 2 3 4 5
    fi
    ;;
  *) echo "usage: bash $0 [smoke|full|score|search|api]" >&2; exit 2 ;;
esac
