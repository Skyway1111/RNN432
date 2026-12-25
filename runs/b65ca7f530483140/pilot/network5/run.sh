#!/bin/sh
# Exploratory look at network 5 of trait-trial, about ten minutes on four AVX-512 cores. Usage: run.sh WORKDIR
set -eu
d=$(dirname "$0"); export WORK="$1" ROOT="${ROOT:-.}"
t() { echo; echo "## $1"; shift; "$SCIENCE" "$@"; }
t "Saved shakes: size, retained fate" "$d/shakes.py"
t "Saved shakes: two groups" "$d/groups.py"
t "Fresh stream and shakes, network 5" "$d/fresh.py" 5 96 4
t "Fresh stream and shakes, network 0" "$d/fresh.py" 0 96 4
t "What separates the two groups" "$d/look5.py"
t "Unit 1 in each group" "$d/role.py"
t "Along the frozen direction" "$d/sweep.py" 105
t "Exchange unit 1 at 6,144" "$d/cause.py" 6144
t "Two copies on either side of the edge" "$d/edge.py"
"$SCIENCE" "$d/forks.py" 0 1 2 3 4 > /dev/null
t "Units that split in five networks" "$d/census.py"
