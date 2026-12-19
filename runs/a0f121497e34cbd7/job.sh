#!/bin/bash
set -eu -o pipefail
: "${RNN432_DB:?}" "${SCIENCE:?}" "${TOPIC:?}"
d="runs/${RUN:?}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCH_HOME="$PWD/$d/.cache/torch" CUDA_CACHE_PATH="$PWD/$d/.cache/cuda" TRITON_CACHE_DIR="$PWD/$d/.cache/triton"
export TMPDIR="$XDG_CACHE_HOME/tmp" CUBLAS_WORKSPACE_CONFIG=:4096:8
export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=268435456
mkdir -p "$TMPDIR"
dev=$1 key=$2 script=$3
shift 3
log="$d/.cache/$key.log"
test ! -e "$log"
if [[ "$dev" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
    /usr/bin/time -a -o "$d/.cache/cpu" -f "$key %U %S %e %M %x" "$SCIENCE" -u "$d/$script.py" "$@" 2>&1 | tee "$log"
else
    [[ "$dev" == gpu ]]
    unset CUDA_VISIBLE_DEVICES
    start=$(date +%s%N)
    status=0
    /usr/bin/time -a -o "$d/.cache/driver" -f "$key %U %S %e %M %x" flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$d/$script.py" "$@" 2>&1 | tee "$log" || status=$?
    echo "$key $((($(date +%s%N)-start)/1000000+1)) $status" | tee -a "$d/.cache/gpu"
    exit "$status"
fi
