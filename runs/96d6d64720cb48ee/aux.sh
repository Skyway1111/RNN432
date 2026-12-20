#!/bin/bash
set -eu
d=$(dirname "$0")
mkdir -p "$d/tmp"
export TMPDIR="$d/tmp"
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -mprefer-vector-width=512 -fPIC -shared -Wall -Wextra "$d/physical.cpp" -o "$d/tmp/physical.so"
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fPIC -shared -Wall -Wextra "$d/detail.cpp" -l:libopenblaso.so.0 -o "$d/tmp/detail.so"
