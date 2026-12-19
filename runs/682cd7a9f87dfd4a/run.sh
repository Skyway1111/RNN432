#!/usr/bin/env bash
# From the checkout root, using the protocol interpreter.
set -euo pipefail
: "${RNN432_DB:?}" "${SCIENCE:?}" "${TOPIC:?}" "${RUN:?}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
d="runs/$RUN"
export XDG_CACHE_HOME="$PWD/$d/.cache"
mkdir -p "$XDG_CACHE_HOME"

cpu() { "$SCIENCE" -u "$d/$1.py" "${@:2}"; }
count() { "$SCIENCE" -c 'import sys,numpy as np; print(len(np.load(sys.argv[1])["w"]))' "$d/$1.npz"; }
report() {
    cpu report
    cpu robust
    cpu secondary all
    cpu readout report
    cpu output report
    cpu response report
    cpu ceiling report
    cpu recovery report
    cpu history saved
    cpu split saved 512
    cpu offsite report
    cpu agreement report
}
audit() {
    cpu check cpu
    cpu output smoke
    cpu resample
    cpu audit
    cpu cut_audit saved
    cpu response check
    cpu response audit
    cpu ceiling smoke
    for stage in active late repeat moments output cross; do
        n=$(count "$stage")
        for ((i=0; i<n; i+=32)); do cpu verify "$stage" "$i" 32; done
    done
    cpu verify young 512
    report
}

# Full training requires the single GPU allocation. Rebuild in a private directory.
gpu_job() { bash "$d/job.sh" gpu "$@"; }
regenerate() {
    local original=$d replica repeat_count young_count output_count
    repeat_count=$(count repeat)
    young_count=$(count early)
    output_count=$(count output)
    replica=$(mktemp -d "$d/.cache/replica.XXXXXXXX")
    cp "$d"/*.py "$d"/*.cu "$d/job.sh" "$replica"
    d=$replica
    export RUN=${replica#runs/} XDG_CACHE_HOME="$PWD/$d/.cache"
    mkdir -p "$XDG_CACHE_HOME"
    cpu check cpu
    cpu output smoke
    gpu_job pilot check pilot
    gpu_job development acquire pilot
    cpu score
    cpu verify smoke
    gpu_job prefix acquire pre 0 512
    cpu acquire forecast 0 512
    cpu early lock
    for ((i=0; i<512; i+=32)); do
        gpu_job active$i acquire active "$i" 32
        cpu blocks active "$i" 32
    done
    gpu_job gradient first gpu 512
    cpu first cpu 512
    gpu_job replay acquire active 0 8 replay
    for ((i=0; i<512; i+=64)); do
        gpu_job late$i acquire late "$i" 64
        cpu blocks late "$i" 64
    done
    gpu_job early early 0 "$young_count"
    cpu readout check
    gpu_job ctest readout pilot 0 8
    gpu_job transfer readout run 0 256
    cpu readout pack
    for ((i=0; i<256; i+=64)); do cpu readout score "$i" 64; done
    cpu readout gather
    cpu early pack "$young_count"
    cpu secondary score 2
    cpu secondary score "$young_count"
    gpu_job pilot2 moments pilot
    for ((i=0; i<repeat_count; i+=32)); do
        gpu_job repeat$i moments "$i" 32
        cpu blocks repeat "$i" 32
    done
    cpu blocks package 512 "$repeat_count"
    gpu_job outputdev output gpu 0 0
    gpu_job output output gpu 0 "$output_count"
    cpu output pack "$output_count"
    cpu ceiling smoke
    cpu ceiling full
    cpu response check
    cpu response dev 0 512
    gpu_job forecastdev response pilot
    gpu_job fresh_acquire acquire pre 768 256
    cpu acquire forecast 768 256
    cpu response lock
    gpu_job future response run
    cpu response pack
    cpu offsite 0 2
    cpu offsite 0 256
    cpu offsite 256 256
    cpu offsite pack 512
    cpu agreement 2
    cpu agreement 512
    cpu intervals 512
    cpu recovery 4
    cpu recovery 512
    for ((i=0; i<512; i+=64)); do cpu strata "$i,64"; done
    cpu strata pack 64
    cpu audit "$original"
    report
}
case "${1:-report}" in
    report) report ;;
    audit) audit ;;
    all) regenerate ;;
    *) echo 'Choose report, audit or all.' >&2; exit 1 ;;
esac
