#!/bin/bash
set -euo pipefail
d=$(dirname "$0")
mkdir -p "$d/.cache"
flags=(-std=c++17 -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -shared)
g++ "${flags[@]}" -Iaz/estimators "$d/fast.cpp" -o "$d/.cache/fast.so"
if [[ "${1:-}" == full ]]; then
    g++ "${flags[@]}" -DEXACT_ERFC -Iaz/estimators "$d/fast.cpp" -o "$d/.cache/erfc.so"
    src=e98d0172:runs/e74b2b6b192173b7
    git show 0aeafc66:runs/dab50f91257c74b0/direct.cpp | sed '/extern "C" int speed/,$d' > "$d/.cache/direct.h"
    git show "$src/race.cpp" | sed '/^static double joint/,$d' > "$d/.cache/bank.h"
    git show "$src/sorted.cpp" | sed '/^#include "direct.h"/d' > "$d/.cache/sorted.h"
    g++ "${flags[@]}" -Wno-ignored-attributes -I"$d/.cache" "$d/controls.cpp" \
        az/estimators/hybrid.cpp az/estimators/refine.cpp -lmvec -o "$d/.cache/controls.so"
fi
