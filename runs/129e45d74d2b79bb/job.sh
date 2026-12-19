#!/usr/bin/env bash
# One bounded job. Include Python startup and shutdown in each debit.
set -euo pipefail
: "${RNN432_DB:?}" "${SCIENCE:?}" "${TOPIC:?}"
d="runs/${RUN:?}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME"
device=$1 id=$2 script=$3
shift 3
log="$d/.cache/$id.log"
test ! -f "$log"
if [[ $device == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
    export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=268435456
    /usr/bin/time -a -o "$d/.cache/cpu" -f "$id %U %S %e %M %x" "$SCIENCE" -u "$d/$script.py" "$@" 2>&1 | tee "$log"
else
    [[ $device == gpu ]]
    unset CUDA_VISIBLE_DEVICES
    start=$(date +%s%N)
    status=0
    flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$d/$script.py" "$@" 2>&1 | tee "$log" || status=$?
    printf '%s %d %d\n' "$id" "$((( $(date +%s%N)-start )/1000000+1))" "$status" | tee -a "$d/.cache/gpu_ms"
    exit "$status"
fi
