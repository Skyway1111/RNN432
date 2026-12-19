#!/usr/bin/env bash
# Run from an archive of the pinned commit with the protocol interpreter.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=runs/410a6be8b146b09f
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONPATH=.:$D PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$D/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$XDG_CACHE_HOME"
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
py() { "$SCIENCE" -u "$D/$1.py" "${@:2}"; }
case "${1:-audit}" in
    audit)
        py verify
        py audit
        py joint
        py matched audit
        ;;
    primary)
        py audit --primary
        ;;
    replay)
        py verify
        py collect forecast replay 0
        py collect main replay 0
        py target replay
        py replay
        ;;
    full)
        py verify
        py shuffle pilot
        py target pilot
        py collect forecast run 0 64
        py collect forecast join 64
        py shuffle freeze
        py target freeze
        py collect main run 0 64
        py collect main join 64
        py target train
        for shape in wide long; do
            py collect "$shape" run 0 14
            py collect "$shape" join 14
        done
        py audit
        py joint
        py matched train
        ;;
    *) echo "Usage: bash $D/run.sh {audit|primary|replay|full}" >&2; exit 2;;
esac
