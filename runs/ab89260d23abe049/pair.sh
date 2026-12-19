#!/usr/bin/env bash
# Train a contiguous even block, two serial CPU processes.
set -euo pipefail
dir=$(dirname "$0")
phase=$1
start=$2
last=$3
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
for side in 0 1; do
    /usr/bin/time -a -o "$dir/.cache/costs" -f '%U %S %e %M %x %C' \
      "$SCIENCE" -u "$dir/train.py" "$phase" $(seq $((start+side)) 2 "$last") &
    jobs[side]=$!
done
ret=0
for pid in "${jobs[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
