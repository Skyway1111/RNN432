#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=84b05bf86be40271 TOPIC=rank-refinement
export RNN432_DB="${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}"
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
r=runs/$RUN
export PYTHONPATH=.:$r:$r/.cache/old PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/$r/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" NUMEXPR_NUM_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
mkdir -p "$r/.cache/old"
git archive dcfc389c82b806cca71e2a63055c2959d7f1d622:runs/f433a7cf573d074f | tar -x -C "$r/.cache/old"
science() { "$SCIENCE" -u "$r/$1.py" "${@:2}"; }
reports() {
    science score
    for study in coarse extension repeat forensics wall limit; do
        science "$study" report
    done
}
case "${1:-full}" in
    setup) exit 0 ;;
    quick) science check; science replay quick; reports; exit 0 ;;
    full) ;;
    *) echo "expected setup, quick or full" >&2; exit 2 ;;
esac
science layout
science iid
science check
science controls
science study trial
science coarse trial
science extension trial
OMP_WAIT_POLICY=passive science repeat trial
for phase in forecast observed; do
    for i in 0 3 6 9 12; do
        stop=$((i+3))
        if ((i==12)); then stop=18; fi
        science study "$phase" "$i" "$stop"
    done
    science study collect "$phase"
    if [[ $phase == forecast ]]; then science coarse forecast; science extension forecast; fi
done
OMP_WAIT_POLICY=passive science repeat observe
science forensics trial
science forensics run
science timing
science cross
science wall trial
science wall run
science limit trial
science limit run
science limit audit
reports
science replay
