#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .cache
g++ -std=c++20 -march=native -O3 -Wall -Wextra -fno-math-errno -fPIC -shared kernel.cpp -o .cache/kernel.so -lm
