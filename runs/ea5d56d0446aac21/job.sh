#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
HERE=$(dirname "$0")
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$PWD/$HERE/.cache" TORCH_HOME="$PWD/$HERE/.cache/torch"
mkdir -p "$HERE/.cache"
meter() {
    local log="${COST:-$HERE/.cache/cost.txt}"
    /usr/bin/time -ao "$log" -f "%U %S %e %M %x $*" "$@"
}
if [[ $1 == build ]]; then
    lib=${2:-intervals}
    meter g++ -std=c++20 -Wall -Wextra -O3 -march=native -ffp-contract=off -fPIC -shared -o "$HERE/.cache/$lib.so" "$HERE/$lib.cpp"
else
    program="$1"
    shift
    meter "$SCIENCE" -u "$HERE/$program.py" "$@"
fi
