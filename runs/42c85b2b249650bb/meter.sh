#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"/../..
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONPATH=.
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" TORCH_HOME="$root/cache/torch" MPLCONFIGDIR="$root/cache/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
tag=$1
shift
exec /usr/bin/time -a -f "$tag %U %S %e %M %x" -o "$TMPDIR/jobs.tsv" "$SCIENCE" -u "$root/$1" "${@:2}"
