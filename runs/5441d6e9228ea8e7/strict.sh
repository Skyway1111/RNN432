#!/bin/bash
set -euo pipefail
d=$(dirname "$0")
g++ -std=c++17 -march=native -mprefer-vector-width=512 -O3 -ffp-contract=fast -fno-math-errno -fPIC \
    -shared -Iaz/estimators "$d/strict.cpp" -o "$d/.cache/strict.so"
