#!/bin/bash
set -eu
d=$(dirname "$0")
mkdir -p "$d/tmp"
TMPDIR="$d/tmp" g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fPIC -shared -Wall -Wextra "$d/kernel.cpp" -l:libopenblaso.so.0 -o "$d/tmp/kernel.so"
git show 4441b4c8b32f19ade8670cb9826779a159411f37:runs/c4d7c41e187dddc2/shadow.cpp > "$d/tmp/shadow.cpp"
git show 8ee6c025ce9bb7f7a41c53e92d3af35c61a54245:runs/41b1556e9ac69a4b/pair.cpp > "$d/tmp/pair.cpp"
TMPDIR="$d/tmp" g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fPIC -shared "$d/tmp/pair.cpp" -o "$d/tmp/pair.so"
