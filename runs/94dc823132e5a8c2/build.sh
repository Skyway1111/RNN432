#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .cache
if [[ ${1:-all} != score ]]; then
  git show 76a40aa48e423c0d8aab651fbaa57764c99c4880:runs/cec5c30a125d057e/trainer.cpp > .cache/trainer.cpp
  g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -fno-strict-aliasing \
    -Wall -Wextra -Wno-uninitialized -fPIC -shared .cache/trainer.cpp -o .cache/trainer.so -lmvec
fi
if [[ ${1:-all} != train ]]; then
  g++ -std=c++20 -Wall -Wextra -Wno-uninitialized -O3 -march=native -fPIC -shared ce.cpp -o .cache/ce.so -lmvec
  g++ -std=c++20 -Wall -Wextra -O3 -march=native -ffp-contract=off -fPIC -shared score.cpp -o .cache/score.so
fi
