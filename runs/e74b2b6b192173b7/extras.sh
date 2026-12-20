#!/usr/bin/env bash
set -euo pipefail
d="$(dirname "$0")/.cache"
mkdir -p "$d/.tmp"
for f in layout.py center.py indices.npz hinges.cc release.patch; do
    git show 6dcac19d:runs/0a43bd334e8a6b3e/$f > "$d/$f"
done
patch -s -o "$d/release.cc" "$d/hinges.cc" < "$d/release.patch"
flags=(-std=c++17 -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -shared)
for f in release hinges; do
    g++ "${flags[@]}" "$d/$f.cc" -o "$d/.tmp/$f.so"
done
# Change only the SIMD width, read stride and horizontal sum. Hidden width stays sixteen.
sed -e 's/vector_size(64)/vector_size(32)/' -e 's/grid += 16/grid += 8/' \
    -e '/double total = 0/,$s/i < 16/i < 8/' az/estimators/strata.cpp > "$d/narrow.cpp"
g++ "${flags[@]}" -Dstrata=narrow -c "$d/narrow.cpp" -o "$d/narrow.o"
g++ "${flags[@]}" "$d/narrow.o" "$(dirname "$0")/compact.cpp" "$d/strata.o" -o "$d/narrow.so"
g++ "${flags[@]}" "$(dirname "$0")/batch.cpp" -L"$d" -l:race.so -Wl,-rpath,'$ORIGIN' -o "$d/batch.so"
sed -n '/^static inline void pair_fast/,/^template<int K, bool Weighted/{ /^template<int K, bool Weighted/!p; }' "$(dirname "$0")/race.cpp" > "$d/rng.h"
g++ "${flags[@]}" -Wno-ignored-attributes -I"$d" "$(dirname "$0")/third.cpp" -o "$d/third.so"
