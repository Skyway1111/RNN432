#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
d=runs/f69df4cd328a78c0
mode=${1:-full}
case "$mode" in full|--check|--scores) ;; *) echo 'Choose full, --check or --scores' >&2; exit 2 ;; esac

run_analysis() {
    local script=$1
    shift
    "$SCIENCE" "$d/$script.py" "$@"
}

run_bases() {
    local b
    for b in 0 1 2 3 4 5; do run_analysis "$1" "$b"; done
}

if [[ $mode != --scores ]]; then run_analysis checks; fi
if [[ $mode == full ]]; then run_bases trial; fi
if [[ $mode != --check ]]; then run_analysis report; fi
if [[ $mode == full ]]; then
    echo 'Independent Torch checks of blind forecasts, forward 160-site attribution on E, G and 15 same-dose shams on 56,623,104 Gaussian cases. First 8 reference pairs per base.'
    run_bases verify
fi
for script in necessity stress failure certificate audit onpath; do
    if [[ $mode != --scores ]]; then run_analysis "$script" --check; fi
    if [[ $mode == full ]]; then run_bases "$script"; fi
    if [[ $mode != --check ]]; then run_analysis "$script" --report; fi
    if [[ $mode == full && $script == audit ]]; then run_analysis audit --repeat; fi
done
