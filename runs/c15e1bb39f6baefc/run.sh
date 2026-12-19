#!/usr/bin/env bash
set -euo pipefail
export TOPIC=wrong-teacher RUN=c15e1bb39f6baefc
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
root="runs/$RUN"
cache="$root/.cache"
export XDG_CACHE_HOME="$PWD/$cache" TORCH_HOME="$PWD/$cache/torch"
mkdir -p "$cache"
timed() {
    local name=$1 script=$2
    shift 2
    /usr/bin/time -o "$cache/$name.time" -f "$name %U %S %M %e" "$SCIENCE" -u "$root/$script.py" "$@" | tee "$cache/$name.log"
}
chunk() {
    local first=$1 last=$(($1+$2-1))
    timed "chunk${first}a" core train $(seq "$first" 2 "$last") &
    local job=$!
    timed "chunk${first}b" core train $(seq "$((first+1))" 2 "$last")
    wait "$job"
}
case "${1:-audit}" in
    exact) timed exact exact ;;
    check) timed check check ;;
    pilot) timed pilot core pilot 0 1 ;;
    forecast) timed forecast future "$2" "${3:-$root}" ;;
    chunk) chunk "$2" "$3" ;;
    replay) timed replay core replay 929000 ;;
    pack) timed pack core pack "$2" "${3:-$root}" ;;
    *) echo "bad stage" >&2; exit 1 ;;
esac
