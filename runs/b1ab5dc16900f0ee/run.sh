#!/bin/sh
# quick: score saved races. full OUT: race again on a GPU. PY needs numpy and cupy-cuda12x[ctk] 14.3.
# screens/ holds the exploratory searches for the missing skill. They read scratch files under /tmp/lh.
set -eu
d=$(dirname "$0"); PY=${PY:-python}
if [ "${1:-quick}" = full ]; then
  mkdir -p "$2"; "$PY" "$d/birth.py" "$2/birth.npz"; "$PY" "$d/butterfly.py" "$2/birth.npz" "$2/butterfly.npz"; "$PY" "$d/law.py" "$2/birth.npz" "$2/butterfly.npz"
else
  echo "## One aspect kept"; "$PY" "$d/kept.py" "$d/data/birth.npz"
  echo; echo "## Small changes"; "$PY" "$d/kept.py" "$d/data/butterfly.npz"; "$PY" "$d/grow.py" "$d/data/butterfly.npz"
  echo; echo "## Drift and fate"; cat "$d/screens/law.txt"
fi
