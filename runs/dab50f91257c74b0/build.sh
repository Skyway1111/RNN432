#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -Wno-ignored-attributes -fPIC -shared)
if [[ ${1:-} == avx2 ]]; then
    flags+=(-march=x86-64-v3 -mprefer-vector-width=256)
    g++ "${flags[@]}" direct.cpp -lmvec -o .cache/direct256.so
    g++ "${flags[@]}" .cache/sweep.cpp -o .cache/sweep256.so
    g++ "${flags[@]}" -fmath-errno .cache/gap.cc -o .cache/gap256.so
else
    g++ "${flags[@]}" direct.cpp -lmvec -o .cache/direct.so
fi
