#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TOPIC=gate-polytope RUN=03382b09d9aad5f2
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-"$common/science/bin/python"}
export RNN432_DB=${RNN432_DB:-"$common/rnn432.sqlite3"}
d="runs/$RUN"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HIGHS_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache"
gate_study() {
    local script=$1
    shift
    "$SCIENCE" -u "$d/$script.py" "$@"
}
mode=${1:-quick}
case "$mode" in
    quick|verify|all|report) ;;
    *) echo 'modes quick, verify, all, report' >&2; exit 2 ;;
esac
"$SCIENCE" -c 'import sys,numpy,scipy; print("Python",sys.version,"NumPy",numpy.__version__,"SciPy",scipy.__version__)'
if [[ "$mode" != report ]]; then
    gate_study audit
fi
if [[ "$mode" == all || "$mode" == verify ]]; then
    check=()
    if [[ "$mode" == verify ]]; then check=(--verify); fi
    gate_study run main "${check[@]}"
    gate_study run repeat "${check[@]}"
    gate_study run tiny --n 32 "${check[@]}"
    for spec in restrict rrepeat rsmall rmid rfinal; do
        gate_study restrict "$spec"
    done
    if [[ "$mode" == all ]]; then
        gate_study learn
        gate_study graph
        gate_study dose
        gate_study onegate
        for spec in restrict rrepeat; do gate_study locked "$spec"; done
    fi
    gate_study graph verify
    gate_study dose verify
    for spec in restrict rrepeat; do gate_study locked "$spec" verify; done
fi
gate_study report
for spec in restrict rrepeat rsmall rmid rfinal; do gate_study restrict "$spec" report; done
for spec in restrict rrepeat; do gate_study locked "$spec" report; done
gate_study supplement
for script in dose learn graph onegate; do gate_study "$script" report; done
if [[ "$mode" != report ]]; then
    gate_study small
    gate_study resolve
    gate_study witness
    gate_study controls
    gate_study cross
fi
