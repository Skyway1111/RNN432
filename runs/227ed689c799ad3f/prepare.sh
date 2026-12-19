#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp/{gap,rank}
for s in Makefile iid.cc timer.cc packed.h faces.h flow.cc flow.py place.cc; do
  git show 595ba83fe2ab7278f8721a55aab4937cd2c0dc3b:runs/4602e6c39aead7bd/$s > tmp/gap/$s
done
for s in refine.py sweep.py sweep.cpp; do
  git show a6194a12e2da979b02f6ba29a9e23af69183ba67:runs/84b05bf86be40271/$s > tmp/rank/$s
done
make -s -C tmp/gap .cache/iid.so .cache/timer.so .cache/libflow.so .cache/place.so
g++ -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -std=c++17 -fPIC -shared tmp/rank/sweep.cpp -o tmp/rank/libsweep.so
for s in gap.cc fair.cc; do
  git show 97e73445619d98f94cfd9ddcd96807386e2cdd2e:runs/8912e336ccf5da39/$s > tmp/$s
done
g++ -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -std=c++17 -fPIC -shared tmp/fair.cc -o tmp/fair.so
make -s all tmp/audit.so tmp/points.so tmp/couple.so
