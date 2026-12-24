#!/bin/sh
# Score the saved families, nudges and exchanges. family.py, steer.py and unit.py retrain them from their seeds.
# screens/ holds the exploratory searches, which rebuild states into /tmp/lh with regen.py.
set -eu
d=$(dirname "$0"); export PYTHONPATH=. OPENBLAS_NUM_THREADS=2
echo "## Reading"; "$SCIENCE" "$d/read.py" "$d/data/fam" 59 98 108
echo; echo "## Steering"; "$SCIENCE" "$d/steered.py" "$d/data/steer"
echo; echo "## One unit"; "$SCIENCE" "$d/unitscore.py" "$d/data/unit"
