#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/../.."
: "${SCIENCE:?set SCIENCE to the absolute path of the science Python interpreter}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/torch"
case "${1:-score}" in
    check|verify)
        "$SCIENCE" "$root/probe.py" smoke
        "$SCIENCE" "$root/stress.py" smoke
        "$SCIENCE" "$root/audit.py"
        if [[ "$1" == verify ]]; then
            cp "$root"/*.py "$work/"
            for panel in main replay ages; do "$SCIENCE" "$work/probe.py" "$panel"; done
            "$SCIENCE" "$work/stress.py" main replay
            "$SCIENCE" "$root/audit.py" "$work"
        fi ;;
    score) ;;
    *) echo "usage: bash $0 [score|check|verify]" >&2; exit 2 ;;
esac
"$SCIENCE" "$root/report.py"
"$SCIENCE" "$root/limits.py"
"$SCIENCE" "$root/stress.py" report
