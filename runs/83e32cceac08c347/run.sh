#!/usr/bin/env bash
# Run at the repository root with the pinned SCIENCE interpreter.
set -euo pipefail
export RUN=83e32cceac08c347 TOPIC=clock-persistence
d="runs/$RUN"
: "${SCIENCE:?set SCIENCE to the pinned Python}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCH_HOME="$PWD/$d/.cache/torch"
mkdir -p "$XDG_CACHE_HOME"

check() {
    local script=$1
    shift
    "$SCIENCE" -u "$d/$script.py" "$@"
}
record() { bash "$d/job.sh" "$@"; }

case ${1:-audit} in
    audit)
        check design
        check bundle recount
        check mistake_score audit
        check natural audit
        check report held
        check replay held
        if [[ -f "$d/swapped.npz" ]]; then check swap held 72; fi
        check audit same 384
        if [[ ${2:-} == full ]]; then
            check proof audit
            check audit_extra same 192
            check audit_extra new 192
            check audit new 384
            check natural held 192
            check cost held 128
            check archive full
            if [[ -f "$d/swapped.npz" ]]; then check restart all; fi
        fi
        ;;
    regenerate)
        # New acquisition only in a fresh checkout with an assigned GPU.
        : "${RNN432_DB:?set absolute path to the assigned ledger}"
        test ! -e "$d/.cache/held-0000-cut.npz"
        record cpu precheck train check
        record cpu transfer acquire check
        record gpu pilot train pilot
        record gpu cut acquire held 0 384 cut A NEWP
        record gpu earlyA acquire held 0 384 early A NEWPRGOI
        record gpu earlyB acquire held 0 384 early B NEWPRG
        record cpu heldCut study held 0 384 cut
        for i in 0 96 192 288; do
            record cpu "mid$i" study held "$i" "$((i+96))" A1
            record cpu "land$i" forecast held "$i" 96
            record cpu "pairs$i" risk held "$i" "$((i+96))"
        done
        record cpu frozen forecast freeze
        record cpu riskFrozen risk freeze
        record cpu seal sealed
        record cpu doses dose held
        record cpu swapSeal swap seal
        bash "$d/late.sh"
        for i in 0 96 192 288; do
            bash "$d/measure.sh" A "$i" "$((i+96))"
            bash "$d/measure.sh" B "$i" "$((i+96))"
            record cpu "proof$i" proof held "$i" "$((i+96))"
            if ((i)); then record cpu "extra$i" mistakes held "$i" "$((i+96))"; fi
        done
        record cpu primaryHeld primary held
        record cpu extraResult mistake_score held
        record cpu pack bundle pack
        record cpu compare bundle compare
        record cpu natural natural held 192
        record gpu replayA acquire held 224 232 all A NEWPRGOI replay
        record gpu replayB acquire held 224 232 both B NEWPRG replay
        if [[ -f "$d/swapped.npz" ]]; then
            record gpu cross swap train
            record cpu crossed swap held 72
        fi
        ;;
    *) echo "Usage: bash $d/run.sh [audit [full] | regenerate]" >&2; exit 2 ;;
esac
