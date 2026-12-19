#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .tmp
g++ -std=c++17 -O3 -march=native -fPIC -shared -Wall -Wextra pair.cpp -o .tmp/pair.so
