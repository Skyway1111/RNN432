#!/usr/bin/env bash
# Run from the checkout root with the protocol interpreter and ledger.
set -euo pipefail
: "${SCIENCE:?}" "${RNN432_DB:?}"
export TOPIC=reversal-memory RUN=129e45d74d2b79bb
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=''
d="runs/$RUN"
export XDG_CACHE_HOME="$PWD/$d/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$XDG_CACHE_HOME"
run_cpu_analysis() {
    MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=268435456 "$SCIENCE" -u "$d/$1.py" "${@:2}"
}
run_logged_job() {
    bash "$d/job.sh" "$@"
}
case "${1:-report}" in
    report) run_cpu_analysis report ;;
    audit)
        run_cpu_analysis train check
        run_cpu_analysis forecast check
        run_cpu_analysis first audit
        run_cpu_analysis audit
        run_cpu_analysis report ;;
    all)
        # Only with a new GPU allocation in a clean cache. Adjust chunk sizes to the available lease.
        run_cpu_analysis train check
        run_cpu_analysis forecast check
        run_cpu_analysis first check
        run_cpu_analysis score check 8192 32768
        run_logged_job gpu pilot train pilot
        for offset in 0 8 16 24 32 40 48 56; do
            first=$((962000+offset))
            count=$((offset==56?2:8))
            run_logged_job gpu "train$offset" train train "$first" "$count"
            run_logged_job cpu "predict$offset" forecast "$first" "$count"
            run_logged_job cpu "score$offset" score "$first" "$count" 8192 32768
        done
        run_logged_job gpu replay train replay 962000 1
        run_logged_job gpu inputs first inputs
        run_cpu_analysis pack
        run_cpu_analysis first audit
        run_cpu_analysis audit
        run_cpu_analysis report ;;
    *) echo 'Expected report, audit or all' >&2; exit 2 ;;
esac
