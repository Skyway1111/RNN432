#!/bin/sh
# Score the saved outcomes. "run.sh race DIR" grows and exchanges everything again: about an hour on four AVX-512 cores.
set -eu
d=$(dirname "$0"); export PYTHONPATH=".:$d"
if [ "${1:-}" = race ]; then
  mkdir -p "$2"
  seq 5810001 5810024 | xargs -P 4 -I{} sh -c "'$SCIENCE' '$d/family.py' '$2' 32 {} && '$SCIENCE' '$d/swap.py' '$2' 6 {} && '$SCIENCE' '$d/shake.py' '$2' 12 {}"
  exec "$SCIENCE" "$d/score.py" "$2" 5810001 5810024
fi
"$SCIENCE" "$d/score.py" "$d/data" 5810001 5810024
