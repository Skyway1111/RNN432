#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
dir="$(dirname "$0")"
cache="$(realpath "$dir")/.cache"
mkdir -p "$cache"
export CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache/xdg" TORCHINDUCTOR_CACHE_DIR="$cache/torch" TRITON_CACHE_DIR="$cache/triton"
case "$1" in
    check|pack|audit)
        export CUDA_VISIBLE_DEVICES=''
        cmd=("$SCIENCE" -u "$dir/$1.py" "${@:2}")
        kind=cpu ;;
    smoke|dev|ordinary|transfer)
        cmd=(flock -n "$RNN432_DB.gpu" "$SCIENCE" -u "$dir/train.py" "$@")
        kind=gpu ;;
    *) exit 2 ;;
esac
echo "RUN $* $(date -u +%FT%TZ)"
/usr/bin/time -a -o "$cache/meter" -f "$kind %e %U %S %M %x $*" "${cmd[@]}"
tail -1 "$cache/meter"
