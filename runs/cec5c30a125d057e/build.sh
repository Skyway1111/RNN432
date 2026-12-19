set -eu
cd "$(dirname "$0")"
mkdir -p .cache
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -fno-strict-aliasing \
    -Wall -Wextra -Wno-uninitialized -fPIC -shared trainer.cpp -o .cache/trainer.so -lmvec
