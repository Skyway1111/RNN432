#!/usr/bin/env bash
set -euo pipefail
export RUN=69d63774190d0f13 TOPIC=veto-origin D=runs/69d63774190d0f13 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export RNN432_DB=${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}
export SCIENCE=${SCIENCE:-${RNN432_DB%/*}/science/bin/python}
export XDG_CACHE_HOME="$PWD/$D/cache" TORCH_HOME="$PWD/$D/cache/torch" CUDA_CACHE_PATH="$PWD/$D/cache/cuda" TMPDIR="$PWD/$D/cache/tmp"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
device=$1
mod=$2
shift 2
guard=()
if [[ $device == gpu ]]; then
    guard=(flock -n "$RNN432_DB.gpu")
fi
log="$D/cache/$mod-$*-$$.log"
echo "$log"
"${guard[@]}" /usr/bin/time -ao "$D/cache/cost.txt" -f "$device %e %U %S %M %x $mod $*" "$SCIENCE" -u "$D/$mod.py" "$@" 2>&1 | tee "$log"
