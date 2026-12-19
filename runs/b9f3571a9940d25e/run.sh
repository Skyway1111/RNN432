#!/usr/bin/env bash
# Run from a clean checkout with the protocol SCIENCE interpreter.
set -euo pipefail
export RUN=b9f3571a9940d25e TOPIC=teacher-cross
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
work="runs/$RUN"
cache="$work/.cache"
export XDG_CACHE_HOME="$PWD/$cache"
mkdir -p "$cache"
count=40
orbits=4320
odd_count=40
radial_count=40

run_group() {
    local start=$1 stop=$2 offset item tag
    local -a children=() starts=()
    for offset in 0 1; do
        starts=()
        for ((item=start+offset; item<stop; item+=2)); do starts+=("$item"); done
        tag="group${start}_${offset}"
        /usr/bin/time -a -o "$cache/bill" -f "$tag %U %S %e %M %x" \
            "$SCIENCE" -u "$work/core.py" train "${starts[@]}" > "$cache/$tag.log" &
        children+=("$!")
    done
    local status=0
    for item in "${children[@]}"; do wait "$item" || status=$?; done
    cat "$cache/group${start}_"*.log
    return "$status"
}

score_checkpoints() {
    local base=$1
    "$SCIENCE" "$work/evaluate.py" "$base" "$cache/all.npz"
    "$SCIENCE" "$work/report.py" "$cache/all.npz"
    "$SCIENCE" "$work/forecast_report.py" "$base"
    "$SCIENCE" "$work/odd.py" score "$base" "$base/odd.npz" "$cache/all.npz" "$cache/vrows.npz"
    "$SCIENCE" "$work/audit.py" retain "$cache/all.npz" "$cache/decisions.npz" "$cache/vrows.npz"
    "$SCIENCE" "$work/dynamics.py" "$base" "$orbits" 128 512 1024 2048
    "$SCIENCE" "$work/chart.py" "$cache/decisions.npz" "$cache/contrast.html"
}

case "${1:-audit}" in
    group) run_group "$2" "$3" ;;
    audit)
        "$SCIENCE" "$work/order.py"
        "$SCIENCE" "$work/checks.py"
        "$SCIENCE" "$work/force.py" check 4320
        "$SCIENCE" "$work/audit.py" "$work" "$work/decisions.npz"
        ;;
    score) score_checkpoints "$work" ;;
    full)
        "$SCIENCE" "$work/order.py"
        "$SCIENCE" "$work/checks.py"
        "$SCIENCE" "$work/force.py" check 4320
        "$SCIENCE" "$work/force.py" 42 46080 "$cache"
        "$SCIENCE" "$work/odd.py" forecast "$cache" "$cache/vforce.npz"
        for ((i=947000;i<947000+count;i+=4)); do run_group "$i" "$((i+4))"; done
        "$SCIENCE" "$work/core.py" replay 947000
        "$SCIENCE" "$work/core.py" pack "$count" "$cache"
        "$SCIENCE" "$work/odd.py" train "$odd_count" "$radial_count" "$cache/odd.npz"
        "$SCIENCE" "$work/audit.py" "$cache" "$work/decisions.npz"
        score_checkpoints "$cache"
        ;;
    *) exit 1 ;;
esac
