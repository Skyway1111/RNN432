#!/bin/bash
set -euo pipefail
: "${SCIENCE:?set SCIENCE per swarm/README.md}"
export RUN=41b1556e9ac69a4b TOPIC=shadow-pairs
D=runs/$RUN
export TMPDIR="$PWD/$D/.cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OLD="$TMPDIR/parent" XDG_CACHE_HOME="$TMPDIR"
export PYTHONPATH=.:$OLD
mkdir -p "$OLD/.cache"
measure() {
  /usr/bin/time -a -o "$TMPDIR/meter" -f "$1 %U %S %e %M %x" "${@:2}"
}
build() {
  measure "$1" g++ -O3 -Wall -Wextra -std=c++17 -fPIC -shared -march=native -ffp-contract=fast -fno-math-errno -mprefer-vector-width=512 -I"$OLD" "$2" -o "$3"
}
if [ ! -f "$OLD/ready" ]; then
  git -C "$(git rev-parse --show-toplevel)" archive 4441b4c8b32f19ade8670cb9826779a159411f37:runs/c4d7c41e187dddc2 \
     shadow.cpp reuse.cpp study.py panel.py bias.npz per_context.npz independent.py audit.py | tar xf - -C "$OLD"
  # Keep every PCG64 use in the assigned range, even for unscrambled Sobol initialization.
  sed -i 's/seed = rng(5406000,d)/seed = rng(5454000,d)/' "$OLD/panel.py"
  touch "$OLD/ready"
fi
if [ "$OLD/reuse.cpp" -nt "$OLD/.cache/lib.so" ]; then build base "$OLD/reuse.cpp" "$OLD/.cache/lib.so"; fi
if [[ -f $D/pair.cpp && $D/pair.cpp -nt $TMPDIR/pair.so ]]; then build pair "$D/pair.cpp" "$TMPDIR/pair.so"; fi
if [[ ${1:-} =~ ^(fourth|shared|tables)$ && ( $D/shared.cpp -nt $TMPDIR/shared.so || $D/pair.cpp -nt $TMPDIR/shared.so ) ]]; then
    build shared-build "$D/shared.cpp" "$TMPDIR/shared.so"
fi
replay() { bash "$D/run.sh" "$@"; }
case "${1:-all}" in
    quick)
        replay check
        replay independent_pair short
        replay score quick
        replay verify
        ;;
    dev)
        replay pilot
        replay development
        ;;
    all)
        replay check
        replay project
        replay bench smoke
        replay score smoke
        replay contrast smoke
        replay integrated preflight
        replay bench forecast
        replay contrast predict
        replay integrated predict
        replay live_whole predict
        replay bench reference
        replay score score
        replay bench replay
        replay contrast info
        replay contrast timed
        replay independent_pair
        replay margins
        replay example
        replay attribution
        replay zeros
        replay integrated measure
        replay live_whole score
        replay shared smoke
        replay shared price
        replay fourth test
        replay fourth predict
        replay fourth validate
        replay verify
        ;;
    build) ;;
    *) measure "$1" "$SCIENCE" -u "$D/$1.py" "${@:2}";;
esac
