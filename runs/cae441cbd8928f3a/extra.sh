#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -fPIC -shared -ffp-contract=off -O3 -Wall -Wextra -march=native beta.cpp -o beta.so
