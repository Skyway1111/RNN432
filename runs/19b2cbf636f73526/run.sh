#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$0")
job="$root/job"
paired() { "$root/pair" 1840000 1840128 "$@"; }
case "${1:-audit}" in
    audit)
        "$job" audit.py archived
        "$job" results.py
        "$job" secant.py
        exit ;;
    all)
        "$job" base.py
        "$root/pair" 1840000 1840064 base.py
        "$root/pair" 1840064 1840128 base.py
        paired geometry.py
        "$job" archive.py mask
        paired train.py cut ;;
    replay) "$job" archive.py extract ;;
    *) exit 2 ;;
esac
paired forecast.py
paired velocity.py plan
"$job" archive.py velocity
paired train.py trial
paired train.py repeat
paired velocity.py trial
paired dose.py trial
paired echo.py trial
"$job" archive.py echo
paired velocity.py score
paired dose.py score
paired echo.py score
paired match.py
paired reliability.py
paired score.py
"$job" archive.py score
"$job" audit.py live
"$job" results.py
paired secant.py
"$job" secant.py collect
