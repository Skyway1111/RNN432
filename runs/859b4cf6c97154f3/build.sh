set -euo pipefail
d=$(dirname "$0")
mkdir -p "$d/.cache"
for unit in recurrent axis; do
    g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -fno-strict-aliasing \
        -Wall -Wextra -Wno-uninitialized -fPIC -shared "$d/$unit.cpp" -o "$d/.cache/$unit.so" -lmvec
done
