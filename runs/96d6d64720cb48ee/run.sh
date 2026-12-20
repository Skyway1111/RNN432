#!/bin/bash
set -euo pipefail
: "${SCIENCE:?Set SCIENCE to the protocol interpreter}"
export RUN=96d6d64720cb48ee TOPIC=margin-backward PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
d=runs/$RUN
export TMPDIR="$PWD/$d/tmp" XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$TMPDIR"
(cd "$d" && sha256sum -c freeze.txt)
invoke(){ "$SCIENCE" "$d/$1.py" "${@:2}"; }
case "${1:-quick}" in
    quick)
        invoke score
        invoke extra
        ;;
    checks)
        bash "$d/build.sh"
        bash "$d/aux.sh"
        invoke panel smoke
        invoke reference smoke
        invoke controls smoke
        invoke detail test
        invoke tiny
        ;;
    all)
        bash "$d/run.sh" checks
        if [[ -e "$TMPDIR/p0_0.npz" ]]; then
            echo 'Use a clean checkout for full generation. Cached blocks are never silently reused.' >&2
            exit 1
        fi
        invoke panel predict
        invoke detail predict
        invoke reference batch
        invoke detail moments
        invoke controls batch
        invoke pack primary check
        invoke pack extra check
        bash "$d/run.sh" quick
        ;;
    exploratory)
        bash "$d/build.sh"
        bash "$d/shape.sh"
        invoke shape
        invoke tune
        ;;
    *) exit 2 ;;
esac
