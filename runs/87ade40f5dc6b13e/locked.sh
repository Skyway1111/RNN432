#!/usr/bin/env bash
# One GPU lease chunk, called from the repository root.
set -euo pipefail
: "${TOPIC:?}" "${RNN432_DB:?}" "${SCIENCE:?}"
d="runs/${RUN:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH=.
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME"
id=$1
shift
begin=$(date +%s%N)
rc=0
flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$d/${DRIVER:-train}.py" "$@" 2>&1 | tee "$d/.cache/$id.log" || rc=$?
printf '%s %s %s\n' "$id" "$((($(date +%s%N)-begin)/1000000))" "$rc" | tee -a "$d/.cache/locks.ms"
exit "$rc"
