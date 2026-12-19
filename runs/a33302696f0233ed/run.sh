#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$0")
export SCIENCE=${SCIENCE:-"$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"}
export RNN432_DB=${RNN432_DB:-"$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3"}
export RUN=a33302696f0233ed TOPIC=reversal-edges
case "${1:-audit}" in
    audit)
        "$root/job" verify.py
        "$root/job" cross.py audit
        "$root/job" dissect.py audit
        ;;
    all|replay)
        if [[ "$1" == all ]]; then
            "$root/job" base.py
            "$root/pair" base.py 1720000 1720128
        else
            "$root/job" archive.py restore
        fi
        "$root/pair" forecast.py 1720000 1720128
        "$root/pair" score.py 1720000 1720128 guess
        "$root/job" archive.py freeze
        "$root/pair" train.py 1720000 1720128
        "$root/job" archive.py snapshot
        if [[ "$1" == replay ]]; then exit 0; fi
        "$root/pair" score.py 1720000 1720128 score
        "$root/job" report.py
        "$root/job" verify.py validate
        "$root/pair" specific.py 1720000 1720128 plan
        "$root/job" specific.py swapplan
        "$root/pair" specific.py 1720000 1720128 train
        "$root/job" specific.py swaprun
        "$root/pair" specific.py 1720000 1720128 score
        "$root/job" cross.py
        "$root/job" dissect.py old
        "$root/pair" press.py 1720000 1720128
        "$root/job" dissect.py
        ;;
    *) exit 2 ;;
esac
