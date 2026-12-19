#!/bin/bash
# Run from the repository root. report and verify never use the GPU.
set -eu -o pipefail
export RUN=${RUN:-a0f121497e34cbd7} TOPIC=${TOPIC:-pulse-growth}
[[ $RUN = a0f121497e34cbd7 && $TOPIC = pulse-growth ]]
d=runs/$RUN
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-$common/science/bin/python} RNN432_DB=${RNN432_DB:-$common/rnn432.sqlite3}
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
stamp="replay-$(date -u +%Y%m%dT%H%M%S)-$$"
seq=0
job() {
    seq=$((seq+1))
    local dev=$1
    shift
    bash "$d/job.sh" "$dev" "$stamp-$seq-$1" "$@"
}
cpu() { job cpu "$@"; }
gpu() { job gpu "$@"; }

cohort() {
    cpu check check
    cpu verify_file
    cpu experiment natural
    cpu experiment natural repeat
    for t in 16384 65536 1048576; do cpu experiment terminal "$t"; done
    cpu experiment terminal 1048576 repeat
    cpu growth main
    cpu audit held 0 192
}
active() {
    cpu experiment paired 32768
    cpu experiment paired 65536
    cpu experiment paired 65536 repeat
    cpu acute main
    cpu acute repeat
    cpu credit check
    cpu credit main
    cpu credit repeat
    cpu forecast main
    repair 65536
}
repair() {
    local script
    for script in compensate rescue dose; do
        cpu "$script" "$1"
        cpu "$script" "$1" repeat
    done
    cpu audit_repair "$1" 192
    cpu audit_pairs "$1" 192
    cpu access "$1" audit
    cpu access "$1" repeat
    cpu access "$1" fresh
}
late() {
    for p in 0 1 2 3; do test -s "$d/late$p.npz"; done
    cpu experiment paired 131072
    cpu experiment paired 1048576
    cpu experiment paired 1048576 repeat
    cpu recovery 0
    cpu recovery 2
    cpu recovery report
    repair 1048576
}
limits() {
    local script
    for script in nullspace omitted filter interval partners; do
        cpu "$script" main
        cpu "$script" repeat
    done
    cpu certificate
}
extras() {
    cpu independent score
    cpu future_report verify
    cpu window score
    cpu window score repeat
    cpu audit_pairs window
    cpu figure
}
report() {
    cpu integrity
    cpu verify_file
    cpu certificate
    cpu audit held 0 16
    cpu audit_repair 65536 4
    cpu audit_repair 1048576 4
    cpu readout
}
# One GPU invocation per acquisition stage. Keep its raw blocks in .cache for the next.
train() {
    case "$1" in
        stock) cpu check check; gpu check gpu ;;
        pilot) gpu check dev 16; cpu experiment smoke ;;
        ordinary) gpu acquire ordinary "$2" ;;
        publish) cpu acquire publish; cpu moments ;;
        active) gpu acquire active "$2" ;;
        late) gpu acquire late "$2" "$3" 2 6 ;;
        pack) cpu acquire pack ;;
        audit) cpu audit_returns; gpu audit_returns "${2:-3}" ;;
        future) gpu independent run 4 "$2" "$3" ;;
        second) cpu independent pack ;;
        crossover) gpu window run "$2" ;;
        combine) cpu window pack 192 ;;
        *) echo "Unknown training stage $1" >&2; exit 2 ;;
    esac
}

case ${1:-report} in
    report) report ;;
    verify)
        case ${2:-all} in
            cohort|active|late|limits|extras) "$2" ;;
            all) cohort; active; late; limits; extras; report ;;
            *) exit 2 ;;
        esac ;;
    train) shift; train "$@" ;;
    *) echo 'use report, verify [cohort|active|late|limits|extras], or train STAGE' >&2; exit 2 ;;
esac
