#!/usr/bin/env bash
# From repo root. "scores" uses pinned arrays. "full" rebuilds into a private directory.
set -euo pipefail
export RUN=ea36617cdc169a11 TOPIC=slope-split
D=runs/$RUN
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-$common/science/bin/python} RNN432_DB=${RNN432_DB:-$common/rnn432.sqlite3}
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/$D/_ext" XDG_CACHE_HOME="$PWD/$D/_ext"
mkdir -p "$TMPDIR"
mode=${1:-scores}
export SLOPE_REBUILD=0
run_step() {
    "$SCIENCE" -X faulthandler "$D/$1.py" "${@:2}"
}
if [[ "$mode" == full ]]; then
    export SLOPE_REBUILD=1
    run_step natural blind
    run_step natural prefix
    run_step natural lock
    run_step natural observe
    run_step onset freeze
    run_step onset run
    run_step branches freeze real2048,real8192,sym2048,sym8192
    run_step branches run real2048,sym2048
    run_step chunks real8192
    run_step chunks sym8192
    run_step pulse freeze
    run_step long birth
    run_step pulse run
    run_step pulse repeat
    run_step long lock
    run_step timing prefix
    run_step timing freeze
    run_step timing observe
    run_step long run
    run_step handoff prefix freeze
    run_step transport freeze
    run_step handoff observe
    run_step transport observe
elif [[ "$mode" != scores && "$mode" != replay ]]; then
    echo "usage: bash $D/verify.sh [scores|replay|full]" >&2
    exit 2
fi
run_step records
run_step scores
run_step branch_score
run_step onset_score
run_step pulse_score
run_step bridge
run_step time_score
run_step long score
run_step handoff scores
run_step transport check scores
run_step sensitivity
run_step explain
run_step independent
run_step check_step real2048 real8192 sym2048 sym8192 onset
if [[ "$mode" != scores ]]; then
    run_step replay natural real2048 real8192 sym2048 sym8192
    run_step pulse_replay
    run_step divergence
    run_step direct_replay
fi
