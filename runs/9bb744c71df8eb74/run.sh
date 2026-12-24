#!/bin/sh
# quick: rebuild every reported number from saved finish times. full SHARDS: retrain, SHARDS holds train-32..63.npz from c9bbf31.
set -eu
d=$(dirname "$0"); export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
if [ "${1:-quick}" = full ]; then
  mkdir -p "$3/forks" "$3/fresh"
  seq 32 63 | xargs -P 4 -I{} "$SCIENCE" "$d/fork.py" {} "$2" "$3/forks"
  seq 0 127 | xargs -P 4 -I{} "$SCIENCE" "$d/fresh.py" "$3/fresh" {}
else
  "$SCIENCE" "$d/report.py" "$d/data/forks" "$d/data/skill"
  echo; echo "# Controls on the first cohort"; "$SCIENCE" "$d/controls.py"
  echo; echo "# 128 fresh initializations"; "$SCIENCE" "$d/confirm.py" "$d/data/fresh"
fi
