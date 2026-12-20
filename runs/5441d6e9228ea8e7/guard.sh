#!/bin/bash
set -euo pipefail
d=$(dirname "$0")
patch -s -o "$d/.cache/guard.cpp" "$d/fast.cpp" < "$d/guard.patch"
g++ -std=c++17 -march=native -mprefer-vector-width=512 -O3 -ffp-contract=fast -fno-math-errno -fPIC \
    -shared -Iaz/estimators "$d/.cache/guard.cpp" az/estimators/hybrid.cpp -o "$d/.cache/guard.so"
