#!/bin/bash
set -euo pipefail
: "${SCIENCE:?set SCIENCE per swarm/README.md}"
export RUN=b93ed606725ed386 TOPIC=projection-nodes
D=runs/$RUN
export TMPDIR="$PWD/$D/.cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$TMPDIR" PYTHONPATH=.:$TMPDIR
mkdir -p "$TMPDIR"
measure() {
    /usr/bin/time -a -o "$TMPDIR/meter" -f "$1 %U %S %e %M %x" "${@:2}"
}
if [ ! -f "$TMPDIR/original/shared.cpp" ]; then
    mkdir -p "$TMPDIR/original"
    git archive 4441b4c8b32f19ade8670cb9826779a159411f37:runs/c4d7c41e187dddc2 shadow.cpp study.py | tar xf - -C "$TMPDIR"
    git archive 8ee6c025ce9bb7f7a41c53e92d3af35c61a54245:runs/41b1556e9ac69a4b pair.cpp shared.cpp project.py integrated.py | tar xf - -C "$TMPDIR/original"
    sed -n '/^def design(/,/^def estimate(/{ /^def estimate(/!p; }' "$TMPDIR/original/project.py" > "$TMPDIR/design.py"
    sed -i '1i from study import *' "$TMPDIR/design.py"
    sed -n '/^PLACES=/,/^def copies(/{ /^def copies(/!p; }' "$TMPDIR/original/integrated.py" > "$TMPDIR/oldgrid.py"
    sed -i '1i from study import *\nfrom scipy.special import roots_jacobi, roots_legendre\nfrom scipy.linalg import eigh_tridiagonal\nfrom itertools import permutations\nfrom functools import lru_cache' "$TMPDIR/oldgrid.py"
    mkdir -p "$TMPDIR/.cache"
    ln -sf "$TMPDIR/lib.so" "$TMPDIR/.cache/lib.so"
fi
build() {
    measure "$1" g++ -O3 -std=c++17 -fPIC -shared -march=native -ffp-contract=fast -fno-math-errno -mprefer-vector-width=512 -I"$TMPDIR" "$2" -o "$3"
}
if [ ! -f "$TMPDIR/lib.so" ]; then build original "$TMPDIR/original/shared.cpp" "$TMPDIR/lib.so"; fi
if [[ -f $D/fast.py && $D/fast.py -nt $TMPDIR/fast.so ]]; then
    "$SCIENCE" "$D/fast.py"
    build optimized "$TMPDIR/shared.cpp" "$TMPDIR/fast.so"
fi
if [ ! -f "$TMPDIR/choices.so" ]; then measure choices g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd -fPIC -shared az/panel.cpp -o "$TMPDIR/choices.so"; fi
replay() { bash "$D/run.sh" "$@"; }
case "${1:-quick}" in
    build) ;;
    quick)
        replay nodes
        replay nulls
        replay audit quick
        replay score
        replay diagnose
        replay extend report
        replay sensitivity
        replay s1 report
        ;;
    all)
        replay nodes
        replay grid pilot
        replay experiment smoke
        replay pack smoke
        replay controls pilot
        replay coupled pilot
        replay reference pilot
        replay sign pilot
        replay nulls
        replay experiment run 0 18
        replay additional 18 24
        replay controls predict_controls 0 24
        replay sign run
        replay reference lock
        replay reference run 0 24
        replay controls truth_controls 0 24
        replay coupled run 0 18
        replay pack assemble
        replay direct_stats
        replay extend predict_more 0
        replay extend predict_more 1
        replay extend lock_extra 2
        replay extend validate_extra
        replay extend report 1
        replay sensitivity fresh
        replay s1 smoke
        replay s1 lock
        replay s1 truth
        replay s1 audit
        replay audit deep
        replay score fresh
        replay diagnose fresh
        replay verify
        ;;
    *) measure "$1" "$SCIENCE" -u "$D/$1.py" "${@:2}";;
esac
