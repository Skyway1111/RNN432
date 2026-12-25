#!/bin/sh
# Score saved results. trial.sh and shake.py race again (CUPY needs cupy-cuda12x[ctk] 14.3, SCIENCE needs CUDA torch).
set -eu
d=$(dirname "$0"); export OPENBLAS_NUM_THREADS=6
echo "## Push nine traits and a random direction"; "$SCIENCE" "$d/verdict.py" "$d/data/screen.npz"
echo; echo "## Each network's own direction to wealth"; "$SCIENCE" "$d/compass.py" "$d/data/shake.npz" "$d/data/compass.npy"
echo; echo "## What the directions share"; "$SCIENCE" "$d/common.py"
