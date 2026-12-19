#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -Wno-ignored-attributes -fPIC -shared)
g++ "${flags[@]}" direct.cpp -lmvec -o .cache/direct.so
