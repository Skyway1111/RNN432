#!/usr/bin/env bash
# Full replay from the RNN432 checkout root.
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
rd="runs/f433a7cf573d074f"
export XDG_CACHE_HOME="$PWD/$rd/.cache"
export TMPDIR="$XDG_CACHE_HOME"
mkdir -p "$TMPDIR"
: "${SCIENCE:?Set the protocol SCIENCE interpreter}"
"$SCIENCE" "$rd/verify.py"
"$SCIENCE" "$rd/iid.py"
"$SCIENCE" "$rd/study.py" trial
"$SCIENCE" "$rd/points.py" --trial
"$SCIENCE" "$rd/study.py" forecast
"$SCIENCE" "$rd/study.py" observe 0 6
"$SCIENCE" "$rd/study.py" observe 6 262
"$SCIENCE" "$rd/study.py" observe 262 518
"$SCIENCE" "$rd/study.py" observe 518 774
"$SCIENCE" "$rd/study.py" observe 774 1062
"$SCIENCE" "$rd/study.py" observe 1062 1350
"$SCIENCE" "$rd/study.py" observe 1350 1683
"$SCIENCE" "$rd/study.py" collect
"$SCIENCE" "$rd/study.py" replay
"$SCIENCE" "$rd/analyze.py"
"$SCIENCE" "$rd/audit.py"
"$SCIENCE" "$rd/points.py"
"$SCIENCE" "$rd/timing.py"
"$SCIENCE" "$rd/boundary.py" trial
"$SCIENCE" "$rd/boundary.py" forecast
"$SCIENCE" "$rd/boundary.py" observe 0
"$SCIENCE" "$rd/audit.py" 0
"$SCIENCE" "$rd/boundary.py" observe 1
"$SCIENCE" "$rd/audit.py" 1
"$SCIENCE" "$rd/boundary.py" report
"$SCIENCE" "$rd/dev.py"
