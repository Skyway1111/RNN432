#!/usr/bin/env bash
# Run from the repository root with the pinned science interpreter.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export RUN=3bfc1e5309dad113 TOPIC=promotion-force
d="runs/$RUN"
common="$(git rev-parse --path-format=absolute --git-common-dir)"
export SCIENCE="${SCIENCE:-$common/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
mode=${1:-audit}
mkdir -p "$d/.cache"
if [[ -z "${PROMOTION_CACHE:-}" ]]; then
    export PROMOTION_CACHE="$(mktemp -d "$d/.cache/replay.XXXXXX")"
    trap 'rm -r -- "$PROMOTION_CACHE"' EXIT
fi
c="$PROMOTION_CACHE"
job() { bash "$d/job" "$@"; }
pair() { bash "$d/pair" "$1" 973000 48 "${@:2}"; }
score_group() {
    job "scores$1" measure.py "$1" 24 > "$c/scores$1.log"
    job "choice$1" choice.py "$1" 24
    job "swapScores$1" conditional.py score "$1" 24
    job "polScores$1" polarity.py score "$1" 24 > "$c/polScores$1.log"
    job "doseScores$1" dose.py score "$1" 24 > "$c/doseScores$1.log"
    job "tails$1" tails.py "$1" 24 4096 > "$c/tails$1.log"
}
scores() {
    score_group 973000 & a=$!
    score_group 973024 & b=$!
    rc=0
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    (( rc == 0 ))
}
report() {
    job summary report.py
    job choice_summary hreport.py
    job mean_summary sreport.py
    job signs_summary follow.py
    job dose_summary dose.py summary
    job mechanism mechanism.py
}

if [[ "$mode" == scores ]]; then scores; exit; fi
if [[ "$mode" == report ]]; then report; exit; fi
if [[ "$mode" != all && "$mode" != audit ]]; then exit 2; fi
job pilot audit.py preflight
if [[ "$mode" == all ]]; then
    pair prefix
else
    job recover archive.py recover
fi
job forecast predict.py 973000 48 > "$c/predict.log"
job sign polarity.py predict 973000 48 > "$c/polarity.log"
if [[ "$mode" == all ]]; then
    job freeze archive.py freeze
    job freezeSign archive.py sign
    pair suffix
    pair hsuffix
    pair swap 1024
    pair pol 1024
    pair dose 256
    job compare audit.py compare
    job forecasts archive.py pred
else
    job forecasts archive.py pred
    job replay audit.py replay
fi
scores
job verify verify.py
report
job lockPilot lock.py pilot 972980 1
job lockForecast lock.py predict 973000 48 > "$c/lockForecast.log"
job lockFreeze lock.py freeze
job lockRun lock.py run 973000 48 > "$c/lockRun.log"
job lockReplay lock.py all 973000 1 --check
job lockSummary lock.py report
job releasePilot release.py all 972980 1
job releasePredict release.py predict 973000 32 > "$c/releasePredict.log"
job releaseFreeze release.py freeze 973000 32
job releaseRun release.py run 973000 32 > "$c/releaseRun.log"
job releaseReplay release.py all 973000 1 --check
job releaseSummary release.py report 973000 32
awk '$1~/^[0-9]/ {cpu+=$1+$2; if ($3>rss) rss=$3}
     END {print "Total CPU s",cpu,"max per-process KiB",rss}' "$c"/*.cost
