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
    local first=$1 last=$(($1+$2-1)) script=$3 mode=$4
    timed "$script${first}a" "$script" "$mode" $(seq "$first" 2 "$last") &
    local job=$!
    timed "$script${first}b" "$script" "$mode" $(seq "$((first+1))" 2 "$last")
    wait "$job"
}
score() {
    timed score score "$cache"
    timed report report "$cache"
    timed switch switch "$cache"
    timed recount audit "$cache"
}
case "${1:-audit}" in
    exact|limits|check|moments) timed "$1" "$1" ;;
    centered) timed centered centered "$root" ;;
    support) timed support support "$root" ;;
    pilot) timed pilot core pilot 0 1 ;;
    suffix_check) timed suffix_check suffix check ;;
    smoke)
        timed dry smoke
        timed dry_report report "$cache/smoke"
        timed dry_switch switch "$cache/smoke"
        ;;
    forecast) timed forecast future "$2" "$cache" ;;
    chunk) chunk "$2" "$3" core train ;;
    resume) chunk "$2" "$3" core length10 ;;
    suffix) chunk "$2" "$3" suffix "$4" ;;
    replay) timed replay core replay 929000 ;;
    pack)
        timed pack core pack 32 "$cache"
        timed suffix_pack suffix pack "$2" "$3" "$cache"
        ;;
    score) score ;;
    audit)
        timed audit_exact exact
        timed audit audit "$root"
        timed audit_switch switch "$root"
        timed audit_centered centered "$root"
        ;;
    full)
        timed exact exact
        timed check check
        timed suffix_check suffix check
        timed limits limits
        timed moments moments
        timed forecast future 32 "$cache"
        for ((first=929000; first<929032; first+=4)); do
            chunk "$first" 4 core train
        done
        timed replay core replay 929000
        suffix_count=22
        horizon=4096
        chunk 929010 "$suffix_count" suffix "$horizon"
        bash "$0" pack "$suffix_count" "$horizon"
        timed full_centered centered "$cache"
        timed full_support support "$cache"
        score
        ;;
    *) echo "unknown stage" >&2; exit 1 ;;
esac
