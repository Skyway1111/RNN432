#!/usr/bin/env bash
# Run at checkout root with the protocol interpreter and ledger.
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
stage=${1:-report}
case "$stage" in
    report|audit|all) ;;
    *) echo 'Expected report, audit or all' >&2; exit 2 ;;
esac
if [[ $stage != report ]]; then
    for script in train forecast first aged; do
        run_cpu_analysis "$script" check
    done
fi
if [[ $stage == all ]]; then
    # Regeneration needs a GPU allocation, clean run cache, and archived commit 6b57daa.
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
    run_cpu_analysis archive 64
    run_cpu_analysis moment prepare
    run_cpu_analysis choices prepare
    run_cpu_analysis tail prepare
    run_logged_job gpu clock_pilot aged pilot
    count=48
    run_logged_job gpu clock_train aged train 962010 "$count"
    run_logged_job gpu clock_replay aged replay 962010 1
    run_cpu_analysis aged score "$count"
fi
if [[ $stage != report ]]; then
    run_cpu_analysis first audit
    run_cpu_analysis audit
    run_cpu_analysis moment audit
    run_cpu_analysis choices audit
    run_cpu_analysis tail audit
    run_cpu_analysis aged audit
    run_cpu_analysis drift
fi
for script in report moment aged archive choices tail; do
    run_cpu_analysis "$script" report
done
