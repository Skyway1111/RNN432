#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TOPIC=revision-clock RUN=caa5097597ff54d2
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/runs/$RUN/.cache/library" MPLCONFIGDIR="$PWD/runs/$RUN/.cache/mpl"
work="runs/$RUN"
script() { "$SCIENCE" -u "$work/$1.py" "${@:2}"; }

case "${1:-report}" in
  report) script report ;;
  chart) script figure; echo "$work/.cache/clock.html" ;;
  all)
    mkdir -p "$work/.cache"
    script preflight
    script probe smoke
    script probe develop
    script probe start
    script forecast develop
    script forecast freeze
    script destinations smoke
    script destinations develop
    script choices smoke
    script choices seal
    script measure
    script verify smoke
    script verify audit
    script choices grade 0
    script verify choices
    script choices grade 1
    for block in 0 1 2; do script verify "$block"; done
    script diagnose smoke
    script diagnose run
    script report pack
    ;;
  *) echo "Choose report, chart or all" >&2; exit 2 ;;
esac
