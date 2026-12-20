#!/usr/bin/env bash
set -euo pipefail
d="$(dirname "$0")"
: "${SCIENCE:?Use the shared science interpreter}"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$d/.cache"
export TMPDIR="$XDG_CACHE_HOME"
build() {
    git show 0aeafc66f1b7b6327c68434047fed9814336975a:runs/dab50f91257c74b0/direct.cpp |
        sed '/extern "C" int speed/,$d' > "$d/.cache/direct.h"
    git show 73f14dd2:runs/72f6010502896e30/points.cc > "$d/.cache/stagger.cc"
    cp "$d/.cache/direct.h" "$d/.cache/net.h"
    git show 73f14dd2:runs/72f6010502896e30/points.py |
        sed -n '/^def allocate/,/^@cache/{ /^@cache/!p; }' |
        sed 's/2407000/5412001/g' > "$d/.cache/points.py"
    local flags=(-std=c++17 -march=native -O3 -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -Wno-ignored-attributes)
    local f
    for f in strata rivals rivals_grid refine; do
        g++ "${flags[@]}" -Dsweep=sweep_$f -c "az/estimators/$f.cpp" -o "$d/.cache/$f.o"
    done
    g++ "${flags[@]}" -I"$d/.cache" -shared "$d"/.cache/{strata,rivals,rivals_grid,refine}.o "$d"/.cache/stagger.cc "$d"/race.cpp -lmvec -o "$d/.cache/race.so"
}
report() {
    "$SCIENCE" "$d/score.py"
    "$SCIENCE" "$d/chart.py"
}
challenge_build() {
    bash "$d/extras.sh"
    bash "$d/history.sh"
}
case "${1:-report}" in
    report) report ;;
    price) shift; "$SCIENCE" "$d/price.py" "$@" ;;
    build) build; challenge_build ;;
    verify) build; challenge_build
        "$SCIENCE" -u "$d/audit.py" check
        for script in supplement historical third sorted_bank batch strong stress; do
            "$SCIENCE" -u "$d/$script.py" --quick
        done
        report ;;
    replay) build; challenge_build
        bash "$d/build_cost.sh"
        for mode in check calibrate pilot main repeat; do
            "$SCIENCE" -u "$d/audit.py" "$mode"
        done
        for script in supplement setup batch third sorted_bank historical strong stress; do
            "$SCIENCE" -u "$d/$script.py"
            if [[ "$script" == sorted_bank || "$script" == strong ]]; then "$SCIENCE" -u "$d/$script.py" --repeat; fi
        done
        report ;;
    *) "$SCIENCE" -u "$d/audit.py" "$@" ;;
esac
