#!/usr/bin/env bash
set -euo pipefail
: "${RNN432_DB:?}" "${SCIENCE:?}" "${TOPIC:?}"
d="runs/${RUN:?}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$XDG_CACHE_HOME"
dev=$1 tag=$2 script=$3
shift 3
log="$d/.cache/$tag.log"
test ! -f "$log"
call=(/usr/bin/time -a -o "$d/.cache/$dev.cost" -f "$tag %U %S %e %M %x" "$SCIENCE" -u "$d/$script.py" "$@")
status=0
if [[ $dev == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
    "${call[@]}" >"$log" 2>&1 || status=$?
else
    [[ $dev == gpu ]]
    unset CUDA_VISIBLE_DEVICES
    spent=$(awk '{m+=$2}END{print m+0}' "$d/.cache/gpu.ms" 2>/dev/null || printf 0)
    available=$(((3890000 - spent)/1000))
    (( available > 0 ))
    start=$(date +%s%N)
    flock -n "$RNN432_DB.gpu" timeout --kill-after=3 "$available" "${call[@]}" >"$log" 2>&1 || status=$?
    printf '%s %d %d\n' "$tag" "$((( $(date +%s%N)-start )/1000000+1))" "$status" | tee -a "$d/.cache/gpu.ms"
fi
cat "$log"
exit "$status"
