#!/bin/sh
# Grow every network of the registered test into DIR, on four cores. About 80 minutes.
set -eu
d=$(dirname "$0"); o=$1; mkdir -p "$o"; export PYTHONPATH=".:$d"
each() { n=$1; shift; xargs -P 4 -n "$n" "$@"; }
seq 5850000 5850095 | each 4 "$SCIENCE" "$d/life.py" "$o"
"$SCIENCE" "$d/events.py" "$o" "$o/events.npy"
seq 0 7 | xargs -P 4 -I{} "$SCIENCE" "$d/block.py" "$o" "$o/events.npy" {} 8
seq 5850000 5850095 | each 4 "$SCIENCE" "$d/forbid.py" "$o"
seq 5851000 5851047 | each 4 "$SCIENCE" "$d/rescale.py" "$o" 4096
seq 5851000 5851047 | each 4 "$SCIENCE" "$d/push.py" "$o"
seq 5852000 5852095 | each 4 "$SCIENCE" "$d/scales.py" "$o"
"$SCIENCE" "$d/pick.py" "$o" 16 | each 1 "$SCIENCE" "$d/edge.py" "$o" "$o"
seq 5853001 5853006 | each 1 "$SCIENCE" "$d/family.py" "$o" 32
for s in 5853001 5853002 5853003 5853004 5853005 5853006; do
  seq 0 3 | xargs -P 4 -I{} "$SCIENCE" "$d/mix.py" "$o" "$o" 256 {} 4 $s
done
seq 400 431 | each 4 "$SCIENCE" "$d/lives.py" "$o"
