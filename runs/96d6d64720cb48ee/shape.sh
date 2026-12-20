#!/bin/bash
set -eu
d=$(dirname "$0")
export TMPDIR="$d/tmp"
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fPIC -shared -Wall -Wextra -I"$d/tmp" "$d/shape.cpp" -o "$d/tmp/shape.so"
