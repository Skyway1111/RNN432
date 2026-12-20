#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=21f0308002648ada TOPIC=fourth-threat
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. CUDA_VISIBLE_DEVICES=''
d="$PWD/runs/$RUN"
mkdir -p "$d/.cache"
export XDG_CACHE_HOME="$d/.cache" TMPDIR="$d/.cache" TORCH_HOME="$d/.cache/torch"
measure() {
  /usr/bin/time -a -o "$d/meter.log" -f "%U %S %e %M %x $*" "$SCIENCE" -u "$d/$1.py" "${@:2}"
}
measure "$@"
