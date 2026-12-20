set -eu
d=$(dirname "$0")
mkdir -p "$d/.tmp"
export TMPDIR="$PWD/$d/.tmp"
g++ -std=c++17 -shared -fPIC -O3 -march=native -fopenmp-simd az/panel.cpp -o "$d/.tmp/panel.so"
