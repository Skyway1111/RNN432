set -eu
mkdir -p "$WORK"/{cache,tmp}
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -fno-strict-aliasing -fPIC -shared "$WORK/scores.cpp" -o "$WORK/cache/new.so"
mv "$WORK/cache/new.so" "$WORK/cache/scores.so"
