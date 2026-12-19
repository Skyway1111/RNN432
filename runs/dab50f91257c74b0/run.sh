#!/usr/bin/env bash
# Run from checkout root with SCIENCE pointing to the protocol Python.
set -euo pipefail
root=$(dirname "$0")
mode="${1:-quick}"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/rnn432-dab50f91257c74b0/cache}"
d="$root"
if [[ "$mode" == full ]]; then
    mkdir -p "$root/.cache"
    d=$(mktemp -d "$root/.cache/replay.XXXXXXXX")
    cp "$root"/{*.py,*.sh,*.cpp,measured} "$d/"
    echo "Regenerating into $d"
fi
export PYTHONPATH=.:"$d/.cache"
bash "$d/setup.sh"
bash "$d/build.sh"
if [[ "$mode" == quick ]]; then
    "$SCIENCE" "$d/verify.py"
    exit
fi
if [[ "$mode" != full ]]; then echo 'Use quick or full' >&2; exit 1; fi
run() {
    local script=$1
    shift
    "$d/measured" "$script" "$SCIENCE" -u "$d/$script.py" "$@"
}
run direct
run controls
run forecast dev
run forecast 1 2 0
run forecast {3..20}
run audit dev
run audit full
run high dev
run high freeze
run reference dev
for phase in 'timing dev' 'timing full' 'timing paired' 'bracket dev' 'bracket full'; do
    read -r script action <<< "$phase"
    "$d/measured" "$action" taskset -c 5 "$SCIENCE" -u "$d/$script.py" "$action"
done
run report dev > "$d/.cache/dry.txt"
run reference 1 0
run reference 2 4 6 8
run reference 3 5 7 9 11 13 15 17 19
run reference 10 12 14 16 18 20
for start in 0 48 96 144; do run reference repeat "$start"; done
run high score
run attribution dev
run attribution full
run gates dev
run gates full
run effect dev
run effect full
for phase in dev full; do
    "$d/measured" "sensitivity-$phase" taskset -c 5 "$SCIENCE" -u "$d/sensitivity.py" "$phase"
done
for phase in dev 0 48 96 144; do
    "$d/measured" "replay-$phase" taskset -c 5 "$SCIENCE" -u "$d/replicate.py" "$phase"
done
"$d/measured" avx2 bash "$d/build.sh" avx2
for script in isa reuse; do
    for phase in dev full; do
        "$d/measured" "$script-$phase" taskset -c 5 "$SCIENCE" -u "$d/$script.py" "$phase"
    done
done
run report full > "$d/result.txt"
run verify
