#!/usr/bin/env bash
set -euo pipefail
d="$(dirname "$0")/.cache"
mkdir -p "$d/old"
for f in faces.h packed.h place.cc; do
    git show 595ba83f:runs/4602e6c39aead7bd/$f > "$d/old/$f"
done
for f in line.h spin.h vect.h; do
    git show bcc1c82d:runs/cd622103c1d7747d/$f > "$d/$f"
done
for f in clock.cc crossing.cc place.cc; do
    git show 73f14dd2:runs/72f6010502896e30/$f > "$d/$f"
done
git show 0aeafc66:runs/dab50f91257c74b0/direct.cpp > "$d/.tmp/direct.cpp"
git show 6dcac19d:runs/0a43bd334e8a6b3e/switch.cc > "$d/switch.cc"
flags=(-std=c++17 -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -shared -I"$d" -I"$d/old" -Wno-ignored-attributes)
for f in crossing place clock switch .tmp/direct; do
    g++ "${flags[@]}" "$d/$f.$([[ $f == .tmp/direct ]] && echo cpp || echo cc)" -lmvec -o "$d/${f##*/}.so"
done
g++ "${flags[@]}" "$(dirname "$0")/sorted.cpp" -o "$d/sorted.so"
