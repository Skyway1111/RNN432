set -euo pipefail
cd "$(dirname "$0")"
for j in 125 150 175 200 250 300; do
    g++ -O3 -DROT=2 -DFACTOR="($j/100.)" -march=native -std=c++17 -ffp-contract=fast -fno-math-errno -mprefer-vector-width=512 -I.cache/old -shared -fPIC affine.cc -o ".cache/slope$j.so"
done
