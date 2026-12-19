#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .cache
g++ -std=c++17 -march=native -O3 -ffp-contract=fast -fPIC -shared kernel.cpp -lmvec -o .cache/kernel.so
