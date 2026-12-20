#!/usr/bin/env bash
# From repo root with SCIENCE set. Recommended: bash runs/ea5d56d0446aac21/run.sh audit
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export RUN=ea5d56d0446aac21 TOPIC=revision-flux
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
DIR="runs/$RUN"
job() { bash "$DIR/job.sh" "$@"; }
build() { for lib in intervals global law; do job build "$lib"; done; }
report() {
    cat "$DIR/overview.txt"
    echo
    cat "$DIR"/{plan,locks,checks}.txt
    job report 0 0r 1 2 3
    job outside report
    job path report 0
    job witness
    job law report 0
    job reach report 0
    job means report 0
    for mode in test repeat balance balance-repeat; do job steer report 6 "$mode"; done
    job reproject report 7
}
forecast() {
    job build frozen
    trap 'job build intervals' EXIT
    for g in "$@"; do
        job forecast "$g" 128 2048 4096
        job seal "$g"
    done
    job build intervals
    trap - EXIT
}
validate() {
    (cd "$DIR" && sha256sum -c --quiet SHA256SUMS)
    job audit
    job live 0 2 subset
    job verify 0 2 8 1
    job verify 3 128 8 16
    job tails 2
    job finalcheck 2 1
    job steercheck 1
    report | diff -u "$DIR/result.txt" -
}
case ${1:-report} in
  report) build; report ;;
  audit) build; validate ;;
  primary)
    build
    forecast 0
    job live 0 128
    job live 0 128 repeat
    job verify 0 128 12 1
    job report 0 0r ;;
  full)
    build
    forecast 0 1 2 3
    for g in 0 1 2 3; do job live "$g" 128; job outside "$g" 128; done
    job live 0 128 repeat
    job path 0 128 2048
    job law 0 128 4096
    job reach lock 0 128
    job reach test 0 128 2048
    job means 0 128
    for mode in lock test repeat balance balance-repeat; do job steer "$mode" 6 128; done
    for mode in forecast live repeat; do job reproject "$mode" 7 56; done
    job verify 0 128 12 1
    job verify 0 128 4 16 repeat
    for g in 1 2; do job verify "$g" 128 4 16; done
    job tails 128
    job finalcheck 128 16
    job steercheck 12
    validate ;;
  *) echo 'expected report, audit, primary or full' >&2; exit 2 ;;
esac
