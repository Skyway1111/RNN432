#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RUN=ffcfa5c88957db40 TOPIC=update-coherence
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=../.. PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/.cache"
: "${SCIENCE:?use the protocol science interpreter}"
case "${1:-verify}" in
    verify) "$SCIENCE" verify.py ;;
    full)
        for split in primary late; do "$SCIENCE" run.py "$split" forecast; done
        "$SCIENCE" select_pair.py primary
        for split in primary late; do "$SCIENCE" run.py "$split" observe; done
        "$SCIENCE" couple.py primary
        "$SCIENCE" challenge.py primary
        "$SCIENCE" conditional.py primary
        "$SCIENCE" challenge.py primary --confirm
        "$SCIENCE" recovery.py primary 256
        "$SCIENCE" followup.py pulse
        "$SCIENCE" followup.py midpoint
        for split in primary late; do
            "$SCIENCE" report.py "$split"
            "$SCIENCE" sites.py "$split"
        done
        "$SCIENCE" pair_report.py primary
        "$SCIENCE" cases.py
        "$SCIENCE" example.py
        "$SCIENCE" speed.py
        "$SCIENCE" verify.py
        ;;
    *) echo "usage: $0 [verify|full]" >&2; exit 2 ;;
esac
