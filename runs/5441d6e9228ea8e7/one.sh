#!/bin/bash
set -euo pipefail
d=$(dirname "$0")/.cache
g++ -O3 -march=native -std=c++17 "$d/../one.cpp" -L"$d" -l:fast.so -l:controls.so -Wl,-rpath,'$ORIGIN' -o "$d/one"
