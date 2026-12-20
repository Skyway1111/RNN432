#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TOPIC=prefix-shift RUN=3eefa40cb3b5617d
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-"$common/science/bin/python"}
export RNN432_DB=${RNN432_DB:-"$common/rnn432.sqlite3"}
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d="runs/$RUN"
export XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"
study() {
    local file=$1
    shift
    "$SCIENCE" -u "$d/$file.py" "$@"
}
mode=${1:-quick}
case "$mode" in quick|report|verify|all) ;; *) echo 'quick | report | verify | all' >&2; exit 2;; esac
"$SCIENCE" -c 'import numpy,scipy,sys; print("Python",sys.version,"NumPy",numpy.__version__,"SciPy",scipy.__version__)'
sha256sum -c "$d/lock.sha256" "$d/tails.sha256" "$d/explore.sha256"
if [[ "$mode" != report ]]; then
    study check
    for group in A B C S; do
        limit=()
        if [[ "$mode" == quick ]]; then
            limit=(1)
        fi
        if [[ "$mode" == all ]]; then
            study study fit "$group"
        else
            study study fit "$group" 1
        fi
        study study test "$group" "${limit[@]}"
        study verify "$group" "${limit[@]}"
        if [[ "$mode" != all ]]; then limit=(1); fi
        if [[ "$group" != S ]]; then
            for script in tails finite pairs shrink candidates; do
                study "$script" "$group" "${limit[@]}"
            done
            if [[ "$group" != C ]]; then study native "$group" "${limit[@]}"; fi
        fi
        if [[ "$mode" == quick ]]; then break; fi
    done
    study tiny
    study gauge "$mode"
fi
if [[ "$mode" != quick ]]; then
    study report
    study tail_report
    study extras finite
    study extras pairs
    study shrink report
    study candidates report
    study native report
fi
