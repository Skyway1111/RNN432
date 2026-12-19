#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")/.cache
mkdir -p "$d"/old
copy() {
    local oid=$1 dir=$2 dest=$3 f
    shift 3
    for f; do git show "$oid:runs/$dir/$f" > "$d/$dest/$f"; done
}
copy 595ba83fe2ab7278f8721a55aab4937cd2c0dc3b 4602e6c39aead7bd old \
    faces.h packed.h flow.cc place.cc flow.py Makefile iid.cc
copy 0aeafc66f1b7b6327c68434047fed9814336975a dab50f91257c74b0 . direct.cpp
copy a6194a12e2da979b02f6ba29a9e23af69183ba67 84b05bf86be40271 . refine.py sweep.cpp sweep.py
copy 144c9320f1f5ffa892745c7d0361045589662024 a0f121497e34cbd7 . ordinary.npz
sha256sum "$d"/ordinary.npz
make -s -C "$d"/old .cache/libflow.so .cache/place.so .cache/iid.so
make -s -C "$(dirname "$0")" .cache/direct.so
