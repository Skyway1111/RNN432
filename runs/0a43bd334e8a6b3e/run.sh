#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
export TOPIC=centerline-transfer RUN=0a43bd334e8a6b3e
GITCOMMON="$(git rev-parse --path-format=absolute --git-common-dir)"
export SCIENCE="${SCIENCE:-$GITCOMMON/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$GITCOMMON/rnn432.sqlite3}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$D/.cache" TMPDIR="$D/.tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
T="$TMPDIR/tri"
export PYTHONPATH=".:$D:$T:$T/tmp/rank:$T/tmp/gap:$TMPDIR/gapline"
export REPORT_DIR="$D/raw" TABLE_DIR="$TMPDIR/tables"
run(){ "$SCIENCE" "$D/$1.py" "${@:2}"; }
score(){
    run report
    run fastreport
}
check(){
    (cd "$D" && sha256sum --quiet -c lock.sha256 && sha256sum --quiet -c follow.sha256 && sha256sum --quiet -c outcomes.sha256)
}
build(){
    bash "$D/prepare.sh"
    bash "$D/sources.sh"
    make -s -C "$D" all
    run partition expand
    run cost build
}
audit(){
    run verify quick lines models gauge reference fair
    run choose again
    run verify choose
    run treatment check
    run dose quick repeat
    run partition switchagain
    run partition-check test again
    run follow replay
}
case "${1-score}" in
    score)
        check
        score
        ;;
    build) build ;;
    audit) check; build; audit ;;
    full)
        build
        export REPORT_DIR="$TMPDIR/reproduce"
        mkdir -p "$REPORT_DIR"
        run cohorts
        run forecast quick
        run reference quick
        run treatment quick
        run ablation quick
        run wall quick
        run wall 0 1 cold
        run forecast 0 1 2
        run treatment forecast check
        run dose quick lock
        run ablation lock
        run reference 0 1 2 audit
        run ablation evaluate
        run treatment truth
        run dose truth readout
        run cost 0 1 2 strict setup
        run retime quick 0 1
        run beyond quick 0 1
        run exceptions
        run follow quick 0 1 2
        run fastwall quick 0 1 cold
        run public
        run nextgrid quick 0 1 2
        run within quick
        run within
        run within outer
        run follow pilot truth0 truth1 truth2 active
        run resample quick
        run resample
        audit
        score
        ;;
    *) echo 'choose score, build, audit or full' >&2; exit 2 ;;
esac
