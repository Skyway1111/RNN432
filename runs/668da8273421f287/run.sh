#!/bin/sh
# quick: score the saved times. full OUT: rerun every transplant and control into OUT.
set -eu
d=$(dirname "$0"); p=runs/9bb744c71df8eb74/data; export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
if [ "${1:-quick}" = full ]; then
  mkdir -p "$2"
  seq 0 127 | xargs -P 6 -I{} "$SCIENCE" "$d/transplant.py" twin {} $p/fresh "$2"
  seq 0 191 | xargs -P 6 -I{} "$SCIENCE" "$d/transplant.py" seed {} $p/fresh "$2"
  for k in control align; do seq 0 191 | xargs -P 6 -n 4 "$SCIENCE" "$d/$k.py" "$2"; done
else
  "$SCIENCE" "$d/score.py" "$d/data" $p
fi
