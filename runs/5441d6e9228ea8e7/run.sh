#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
: "${SCIENCE:?Set SCIENCE to the protocol interpreter}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TMPDIR="$PWD/$d/.cache"
mkdir -p "$TMPDIR"
study() { local name=$1; shift; "$SCIENCE" -u "$d/$name.py" "$@"; }
build() {
    sha256sum -c "$d/lock.sha256"
    bash "$d/build.sh" full
    bash "$d/guard.sh"
    bash "$d/strict.sh"
    bash "$d/one.sh"
}
report() {
    study report
    study supplement
    if [[ -f "$d/iid.npz" ]]; then study empirical score; study cross; fi
    if [[ -f "$d/sharing.npz" ]]; then study sharing score; fi
    study chart
}
case "${1:-report}" in
    build) build ;;
    report) report ;;
    verify)
        build
        study controls
        study replay full
        for f in guard strict cold batch empirical sharing; do study "$f" quick; done
        report ;;
    regenerate)
        build
        study study smoke
        rm -f "$d"/.cache/{truth,forecast}{0..5}.npz
        study study forecast
        study study truth
        study guard
        study strict
        study sharing
        study replay full
        report ;;
    reprice)
        build
        study measure quick
        study measure
        study measure repeat
        study batch
        study cold
        study empirical
        report ;;
    *) echo "run.sh [report|build|verify|regenerate|reprice]" >&2; exit 2 ;;
esac
