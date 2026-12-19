#!/usr/bin/env bash
set -euo pipefail
export TOPIC=marginal-release RUN=31cadf3d075f1de3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
root="$PWD/runs/$RUN"
cache="$root/.cache"
export XDG_CACHE_HOME="$cache" TORCH_HOME="$cache/torch"
mkdir -p "$cache"
timed() {
    local name=$1 script=$2
    shift 2
    /usr/bin/time -o "$cache/$name.time" -f "$name %U %S %M %e" "$SCIENCE" -u "$root/$script.py" "$@" | tee "$cache/$name.log"
}
chunk() {
    local mode=$1 first=$2 count=$3
    local last=$((first+count-1))
    timed "$mode${first}a" pulse "$mode" $(seq "$first" 2 "$last") &
    local job=$!
    timed "$mode${first}b" pulse "$mode" $(seq "$((first+1))" 2 "$last")
    wait "$job"
}
case "${1:-audit}" in
    check) timed check check ;;
    smoke) timed ray ray; timed smoke score smoke; timed gradient_check gradient check ;;
    chunk) chunk train "$2" "$3" ;;
    extra) chunk extra "$2" "$3" ;;
    replay) timed replay pulse replay 785000 ;;
    mirror_check) timed mirror_check mirror check ;;
    mirror) timed "mirror$2" mirror $(seq "$2" "$(($2+$3-1))") ;;
    mirror_pack) timed mirror_pack mirror pack "$2" ;;
    pack) timed pack score pack "$2"; timed extra_pack score extra "$3" ;;
    score) timed score score study; timed gradient gradient ;;
    extension) timed extension_check extension check; timed extend extension train
        timed ext_score extension score ;;
    audit) timed audit audit; timed report report; timed ext_report extension report ;;
    full)
        core=40
        supplement=24
        mirrors=28
        bash "$0" check
        bash "$0" smoke
        bash "$0" mirror_check
        for ((i=0; i<core; i+=8)); do
            chunk train "$((785000+i))" 8
        done
        bash "$0" replay
        for ((i=0; i<supplement; i+=8)); do
            chunk extra "$((785000+i))" "$((supplement-i<8 ? supplement-i : 8))"
        done
        bash "$0" mirror 785000 "$mirrors"
        bash "$0" pack "$core" "$supplement"
        bash "$0" mirror_pack "$mirrors"
        bash "$0" score
        bash "$0" extension
        bash "$0" audit
        ;;
    *) echo "Unknown stage" >&2; exit 2 ;;
esac
