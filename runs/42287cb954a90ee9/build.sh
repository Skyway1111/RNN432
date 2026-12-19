#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .cache
for src in "$@"; do
  g++ -std=c++17 -Wall -Wextra -O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared "$src.cpp" -o ".cache/$src.so"
done
