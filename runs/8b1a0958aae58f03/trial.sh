#!/bin/sh
# trial.sh OUT SEED STREAM1 STREAM2 AGE [TRAITS]. CUPY runs the races, SCIENCE runs the pushes.
set -eu
d=$(dirname "$0"); mkdir -p "$1"
"$CUPY" "$d/trial.py" grow "$@"; "$SCIENCE" "$d/trial.py" push "$@"; "$CUPY" "$d/trial.py" race "$@"
