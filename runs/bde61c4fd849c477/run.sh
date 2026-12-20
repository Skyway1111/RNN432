#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")"; pwd)
cd "$D/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$D/.tmp" XDG_CACHE_HOME="$D/.cache" TORCH_HOME="$D/.torch" MPLCONFIGDIR="$D/.mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
exec "$SCIENCE" "$D/$1.py" "${@:2}"
