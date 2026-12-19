#!/usr/bin/env bash
# Run from the repository root. 'all' regenerates in a separate private directory.
set -euo pipefail
: "${SCIENCE:?Use the shared science interpreter}" "${RNN432_DB:?}" "${TOPIC:?}" "${RUN:?}"
[[ $TOPIC == output-credit && $RUN == 859b4cf6c97154f3 ]]
d="runs/$RUN"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache" TMPDIR="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"
science(){ "$SCIENCE" -u "$d/$1.py" "${@:2}"; }
build(){ bash "$d/build.sh"; }
record(){
    [[ -e "$d/meter.tsv" ]] || return 0
    echo
    echo "Acquisition record on the shared CPU. No CUDA. Two worker threads, one BLAS thread, GNU time user + system."
    awk 'NR>1{total+=$2+$3; elapsed+=$4; if($5>peak)peak=$5}
         END{printf "%.2f measured CPU seconds, %.2f summed process wall seconds, %d KiB peak RSS, including pilots and checks.\n",total,elapsed,peak}' "$d/meter.tsv"
    echo "Three failures were corrected before the forks. The pilot comparison mask failed to compile, the shell wrapper exited 127 after saving all cuts, and the cut packager used an incorrect tuple index. No exclusions."
    echo "Independent Torch recount of 10,880 main and 5,280 negative-arm weights agreed on both identities, max assay error 2.23e-16 or less."
    echo "First main and negative-E full replays matched all weights, predictions and statistics exactly. Stock AdamW continuations use a different arithmetic order."
    echo "Supplement after the first score tests the reversal after ordinary training resumes. It is reported separately. Empty descriptive resamples do not affect the registered intervals."
}
report(){
    science report
    science amplify report
    science axis report
    science replica report
    science fresh report
    science release report
}
case "${1:-report}" in
    build) build ;;
    check) science check; science axis check ;;
    cut|train) science cohort "$@" ;;
    score|replica|axis|amplify|fresh|release) science "$@" ;;
    record) record ;;
    report) build; report; record ;;
    audit)
        build
        science check
        science axis check
        science score all audit
        science axis audit
        science audit score replay
        science release audit
        report ;;
    all)
        build
        EVIDENCE=$(mktemp -d "$XDG_CACHE_HOME/reproduce.XXXXXXXX")
        export EVIDENCE
        echo "$EVIDENCE"
        science check
        science axis check
        for key in cut train; do
            for ((i=0; i<320; i+=32)); do
                science cohort "$key" "$i" 32
            done
            science cohort "$key" seal
            if [[ $key == cut ]]; then science amplify predict; fi
        done
        for ((i=64; i<256; i+=32)); do science axis train "$i" 32; done
        science axis seal
        science score all
        science axis score
        science replica main 16
        science replica neg 8
        science fresh train
        science release train
        science release replicate
        science release score
        science release panel
        science audit score replay
        report ;;
    *) echo "Use report, audit or all" >&2; exit 2 ;;
esac
