#!/usr/bin/env bash
# Run from the repository root with the protocol interpreter.
set -eu -o pipefail
: "${SCIENCE:?Set SCIENCE to the protocol Python}"
export TOPIC=first-repair RUN=972411aa2990ca74
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
r=runs/$RUN
export XDG_CACHE_HOME="$PWD/$r/.cache"
export TMPDIR="$XDG_CACHE_HOME" TORCH_HOME="$XDG_CACHE_HOME/torch"
mkdir -p "$TMPDIR"
test -s "$r/verify.py"
"$SCIENCE" -u "$r/study.py" all | tee "$TMPDIR/primary.txt"
"$SCIENCE" "$r/recount.py" "$TMPDIR/primary.txt"
"$SCIENCE" "$r/diagnosis.py"
test -s "$r/online.tsv"
"$SCIENCE" -u "$r/radius.py" all
