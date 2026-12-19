set -euo pipefail
cd "$(dirname "$0")"
for i in 0 1 2; do
    for c in g++ clang++; do
        "$c" -O3 -DROT=$i -march=native -std=c++17 -ffp-contract=fast -fno-math-errno -mprefer-vector-width=512 -I.cache/old -shared -fPIC affine.cc -o ".cache/rot$i$c.so"
    done
done
