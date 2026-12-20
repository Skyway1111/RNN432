#!/bin/bash
set -eu
: "${SCIENCE:?set SCIENCE as in swarm/README.md}"
export RUN=c4d7c41e187dddc2 TOPIC=stochastic-shadow DR=runs/c4d7c41e187dddc2
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=false
export SRC="$PWD/$DR" XDG_CACHE_HOME="$PWD/$DR/.cache" TMPDIR="$PWD/$DR/.cache"
mkdir -p "$TMPDIR"
meter() {
  /usr/bin/time -a -o "$TMPDIR/cost" -f "$1 user=%U sys=%S wall=%e peak_KiB=%M exit=%x" "${@:2}"
}
build() {
  meter build g++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared -march=native -ffp-contract=fast \
    -fno-math-errno -mprefer-vector-width=512 "$DR/shadow.cpp" -o "$TMPDIR/lib.so"
}
if [ "${1:-}" = build ]; then build; exit; fi
if [ "$DR/shadow.cpp" -nt "$TMPDIR/lib.so" ]; then build; fi
if [ "$#" = 0 ] || [ "$1" = all ]; then
  replay() { bash "$DR/run.sh" "$@"; }
  for phase in smoke dev preflight forecast truth score verify independent; do replay "$phase"; done
  if [ "${1:-}" = all ]; then
    for phase in check forecast_whole truth_whole; do replay complete "$phase"; done
    for phase in probecheck probe reusecheck reuse oraclecheck oracle; do replay "$phase"; done
    for phase in sanity predict measure; do replay outer "$phase"; done
    for phase in check forecast validate; do replay pricing "$phase"; done
    for phase in smoke run; do replay audit "$phase"; done
    for phase in test forecast_bias validate_bias; do replay bias "$phase"; done
  fi
else
  case "$1" in
    smoke|dev) file=study ;;
    score) file=score ;;
    quick) file=quick ;;
    recheck) file=recheck ;;
    complete) file=complete ;;
    outer) file=outer ;;
    pricing) file=pricing ;;
    bias) file=bias ;;
    audit) file=audit ;;
    independent) file=independent ;;
    oracle|oraclecheck) file=oracle ;;
    probe|probecheck) file=probe ;;
    reuse|reusecheck) file=reuse ;;
    *) file=panel ;;
  esac
  meter "$1" "$SCIENCE" -u "$DR/$file.py" "$@"
fi
