#!/usr/bin/env bash
set -euo pipefail
export RUN=28fb318d555a4642 TOPIC=arc-grid-risk PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}"
dir="runs/$RUN"
export TMPDIR="$PWD/$dir/_ext" XDG_CACHE_HOME="$PWD/$dir/_ext"
mkdir -p "$TMPDIR"

study() {
    local module="$1"
    shift
    "$SCIENCE" "$dir/$module.py" "$@"
}

case "${1:-quick}" in
    quick)
        study check
        study audit
        ;;
    full)
        study check
        study design rows {0..7} {32..47}
        study moments
        study audit forecast
        study design test {32..47}
        study score pack >/dev/null
        study audit trial
        study align forecast
        study audit align-forecast
        study align test
        study audit align-test
        study transfer run
        study transfer pack
        study audit transfer tilt
        study proposal forecast
        study audit proposal-forecast
        study proposal test
        study proposal pack
        study audit proposal-test
        study proposal simple
        study proposal simple-pack
        study audit quadratic
        study replay run
        study replay pack
        study audit replay
        study replay challenge
        study replay contrast
        study audit contrast
        study scalar forecast
        study audit scalar-forecast
        study scalar test
        study scalar pack
        study audit scalar-test
        ;;
    score) ;;
    *) echo "Use quick, full or score" >&2; exit 2 ;;
esac
study score
for study_name in align transfer proposal replay scalar; do
    study "$study_name" score
done
