#!/usr/bin/env bash
# From the checkout, with SCIENCE and RNN432_DB set as in swarm/README.md.
set -euo pipefail
export TOPIC=self-bifurcation RUN=a7b07172574e89f8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
cd "runs/$RUN"
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache"
mkdir -p "$TMPDIR"
if [[ ${1:-verify} == generate ]]; then
    "$SCIENCE" finite.py predict
    "$SCIENCE" finite.py run
    "$SCIENCE" screen.py 2200000 2217920
    "$SCIENCE" jobs.py screen join 2200000
    for task in forecast observe blind; do
        "$SCIENCE" jobs.py "$task" 0 9999
        "$SCIENCE" jobs.py "$task" join 0
    done
    for task in predict pressure swap timing release; do
        "$SCIENCE" forks.py "$task" 0 9999
        "$SCIENCE" forks.py "$task" join 0
    done
    for task in bracketpred bracket; do
        "$SCIENCE" brackets.py "$task" 0 9999
        "$SCIENCE" brackets.py "$task" join 0
    done
    "$SCIENCE" ring.py forecast
    "$SCIENCE" ring.py run
    "$SCIENCE" force.py forecast
    "$SCIENCE" force.py run
    for task in late complement unaligned; do
        "$SCIENCE" late.py "$task" 0 9999
        "$SCIENCE" late.py "$task" join 0
    done
fi
"$SCIENCE" ring.py verify
"$SCIENCE" force.py verify
"$SCIENCE" replay.py
"$SCIENCE" report.py
"$SCIENCE" followup.py
