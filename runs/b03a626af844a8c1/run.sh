#!/bin/bash
set -euo pipefail
d=runs/b03a626af844a8c1
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCHINDUCTOR_CACHE_DIR="$PWD/$d/.cache/inductor" TRITON_CACHE_DIR="$PWD/$d/.cache/triton" CUDA_CACHE_PATH="$PWD/$d/.cache/cuda"
export TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$XDG_CACHE_HOME/.cache" "$TMPDIR"
src=d6107e3fcfc90d1e7485535e5ddfab13294edc19:runs/e66a82914323b44c
for file in recipe.py train.py check.py grad.cu draw.cu; do
    git show "$src/$file" > "$XDG_CACHE_HOME/$file"
done
exec /usr/bin/time -a -o "$XDG_CACHE_HOME/cost" -f "$* wall=%e cpu=%U+%S rss_KiB=%M status=%x" \
    flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$d/$1.py" "${@:2}"
