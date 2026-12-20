#!/usr/bin/env bash
set -eu
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
r=$(dirname "$0")
export TMPDIR="$PWD/$r/.tmp" XDG_CACHE_HOME="$PWD/$r/.cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
tag=$1
shift
/usr/bin/time -a -o "$r/.tmp/cpu.tsv" -f "$tag %U %S %e %M %x" "$SCIENCE" -u "$r/$@" > "$r/.tmp/$tag.log" 2>&1 || { cat "$r/.tmp/$tag.log"; exit 1; }
tail -4 "$r/.tmp/$tag.log"
