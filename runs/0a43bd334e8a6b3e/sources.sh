#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp/gapline/.cache/old
git show 144c9320f1f5ffa892745c7d0361045589662024:runs/a0f121497e34cbd7/ordinary.npz > .tmp/ordinary.npz
git show 5d898aa0cfbc41c86d359ab0990105d0d13556c5:runs/2231b09a2ca17ca1/late_end.npz > .tmp/late.npz
git show 5d898aa0cfbc41c86d359ab0990105d0d13556c5:runs/2231b09a2ca17ca1/main_end.npz > .tmp/prefix.npz
sha256sum .tmp/ordinary.npz .tmp/late.npz
for f in Makefile affine.cc grid.cc spin.h vect.h line.h line.py; do
    git show bcc1c82de40f828da023d6d13d027e5fd1daa6aa:runs/cd622103c1d7747d/$f > ".tmp/gapline/$f"
done
cp .tmp/tri/tmp/gap/{packed.h,faces.h,place.cc} .tmp/gapline/.cache/old/
make -s -C .tmp/gapline .cache/affine.so .cache/grid.so
