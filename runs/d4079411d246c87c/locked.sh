#!/usr/bin/env bash
# Run from checkout root. One leased acquisition block per invocation.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
d=runs/${RUN:?}
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME"
id=$1
shift
start=$(date +%s%N)
rc=0
flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$@" 2>&1 | tee "$d/.cache/$id.log" || rc=$?
printf '%s %s %s\n' "$id" "$((($(date +%s%N)-start)/1000000))" "$rc" | tee -a "$d/.cache/costs.ms"
exit "$rc"
