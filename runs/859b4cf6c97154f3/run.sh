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
report(){
    science report
    science amplify report
    science axis report
    science replica report
    science fresh report
}
case "${1:-report}" in
    build) build ;;
    check) science check; science axis check ;;
    cut|train) science cohort "$@" ;;
    score|replica|axis|amplify|fresh) science "$@" ;;
    report) build; report ;;
    audit)
        build
        science check
        science axis check
        science score all audit
        science audit score replay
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
        science audit score replay
        report ;;
    *) echo "Use report, audit or all" >&2; exit 2 ;;
esac
