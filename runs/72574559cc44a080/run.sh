#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
: "${SCIENCE:?use the protocol interpreter}"
src=runs/72574559cc44a080
case "${1:-verify}" in
  report) exec "$SCIENCE" "$src/report.py" ;;
  quick)
    "$SCIENCE" "$src/verify.py" quick
    "$SCIENCE" "$src/finite.py" quick
    "$SCIENCE" "$src/supplement.py" quick
    exec "$SCIENCE" "$src/integrity.py" quick ;;
  verify) ;;
  *) exit 2 ;;
esac
work=$(mktemp -d "$src/replay.XXXXXXXX")
cleanup() {
    if [[ -n "${child:-}" ]]; then kill "$child" 2>/dev/null || :; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
cp "$src"/*.py "$work/"
"$SCIENCE" "$work/panel.py" pilot
"$SCIENCE" "$work/panel.py" main
"$SCIENCE" "$work/finite.py" main &
child=$!
"$SCIENCE" "$work/panel.py" repeat
"$SCIENCE" "$work/verify.py"
"$SCIENCE" "$work/supplement.py"
wait "$child"
child=
"$SCIENCE" "$work/integrity.py"
"$SCIENCE" - "$src" "$work" <<'PY'
from pathlib import Path
import sys
import numpy as np
src, work = map(Path, sys.argv[1:])
for name in 'pilot main repeat oracle finite stress edits damage'.split():
    file = name+'.npz'
    with np.load(src/file) as a, np.load(work/file) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
        print(file, 'all arrays identical')
PY
"$SCIENCE" "$work/report.py"
