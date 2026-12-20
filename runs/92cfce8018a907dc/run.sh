#!/usr/bin/env bash
# Run from the RNN432 root in the protocol environment.
set -euo pipefail
export RUN=92cfce8018a907dc TOPIC=adjoint-probit
common=$(git rev-parse --path-format=absolute --git-common-dir)
export RNN432_DB=${RNN432_DB:-"$common/rnn432.sqlite3"}
export SCIENCE=${SCIENCE:-"$common/science/bin/python"}
d=runs/$RUN
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export MKL_NUM_THREADS=2 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/$d/.tmp" XDG_CACHE_HOME="$PWD/$d/.cache" NUMBA_CACHE_DIR="$PWD/$d/.numba" MPLCONFIGDIR="$PWD/$d/.mpl"
mkdir -p "$TMPDIR"
run() { "$SCIENCE" -u "$d/$1.py" "${@:2}"; }
mode=${1:-quick}
if [[ $mode == tables ]]; then
    run report raw
    exit
fi
(cd "$d" && sha256sum -c source.sha256)
if [[ ! -e $d/.tmp/panel.so || az/panel.cpp -nt $d/.tmp/panel.so ]]; then
    bash "$d/build.sh"
fi
if [[ ! -e $d/.tmp/native.so || $d/native.cpp -nt $d/.tmp/native.so ]]; then
    g++ -std=c++17 -shared -fPIC -O3 -march=native -fopenmp-simd -fno-math-errno -mprefer-vector-width=512 "$d/native.cpp" -o "$d/.tmp/native.so"
fi
case $mode in
    timing) run times; exit ;;
    pilots)
        run smoke
        run pilot 768 32
        run dev
        run shapes
        run knots
        run rank
        run risk pilot .tmp
        run projection .tmp pilot
        run gates .tmp pilot
        run scalar .tmp pilot
        run orbit .tmp pilot
        run transfer pilot .tmp
        exit ;;
    quick) opt=(quick) ;;
    all) opt=() ;;
    *) echo 'usage: run.sh [quick|all|tables|timing|pilots]' >&2; exit 1 ;;
esac
where=.tmp/replay-$mode
mkdir -p "$d/$where"
run verify
run branches
run study lock "$where" "${opt[@]}"
run study score "$where" "${opt[@]}"
run replicate "$where" "$mode"
for part in full ref conditional; do run risk "$part" "$where" "${opt[@]}"; done
for part in projection gates scalar orbit; do run "$part" "$where" "$mode"; done
for part in pred truth; do run transfer "$part" "$where" "${opt[@]}"; done
run ages "$where" "${opt[@]}"
run evidence "$mode" "$where"
if [[ $mode == all ]]; then run report "$where"; fi
