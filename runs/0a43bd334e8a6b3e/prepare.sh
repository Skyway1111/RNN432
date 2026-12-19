#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp/tri
sha=3f841d90b75bc6fd19a9f23bd95b9aa4cdf9cdb2
git -C "$(git rev-parse --show-toplevel)" archive "$sha" runs/227ed689c799ad3f | tar -x --strip-components=2 -C .tmp/tri
bash .tmp/tri/prepare.sh
git show 0aeafc66f1b7b6327c68434047fed9814336975a:runs/dab50f91257c74b0/direct.cpp > .tmp/direct.cpp
g++ -O3 -std=c++17 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -Wno-ignored-attributes -fPIC -shared .tmp/direct.cpp -lmvec -o .tmp/direct.so
