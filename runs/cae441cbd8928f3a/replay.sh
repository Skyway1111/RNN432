#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
export RUN=cae441cbd8928f3a TOPIC=teaching-search
common="$(git rev-parse --path-format=absolute --git-common-dir)"
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}" SCIENCE="${SCIENCE:-$common/science/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
export TMPDIR="$here/tmp" XDG_CACHE_HOME="$here/cache" TORCH_HOME="$here/cache/torch" MPLCONFIGDIR="$here/cache/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
bash "$here/build.sh"
study() {
    local file=$1
    shift
    "$SCIENCE" "$here/$file.py" "$@"
}
scores() {
    study report "$@" primary audits extended cross catalog transfer beta robust median
    study witness "$@"
}
case "${1:-scores}" in
    scores) scores ;;
    solve) shift; study solve "$@" ;;
    check)
        study preflight full
        study solve --seed 5591000
        scores
        ;;
    full)
        bash "$here/extra.sh"
        study preflight full
        study design
        study acquire
        study acquire 5591000 32 16384
        study verify rational
        study verify 5591000
        study verify 5591001
        for seed in 5591000 5591054 5591062; do study full "$seed"; done
        study cross
        study catalog smoke
        study catalog propose matched choose
        study catalog truth matched choose
        study guard matched 5
        study transfer propose
        study transfer transfer
        study beta plan
        study beta truth
        study robust
        study median smoke
        study median plan 5592200 128
        study median truth 5592200 128
        study dozen smoke
        study dozen plan
        study dozen truth
        scores live
        ;;
    *) echo 'Use scores, solve, check or full.' >&2; exit 2 ;;
esac
