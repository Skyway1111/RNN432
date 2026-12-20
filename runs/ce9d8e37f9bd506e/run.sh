#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
d="$(dirname "$0")"
case "${1:-check}" in
  check)
    "$SCIENCE" "$d/check.py"
    "$SCIENCE" "$d/reproduce.py" report ;;
  verify)
    temp=$(mktemp -d "$d/verify.XXXXXXXX")
    trap 'rm -rf -- "$temp"' EXIT
    cp "$d"/*.{py,cpp} "$temp/"
    "$SCIENCE" "$temp/reproduce.py" primary &
    main=$!
    "$SCIENCE" "$temp/reproduce.py" secondary &
    extra=$!
    status=0
    wait "$main" || status=1
    wait "$extra" || status=1
    if (( status )); then exit 1; fi
    "$SCIENCE" "$d/reproduce.py" compare "$temp" ;;
  report) "$SCIENCE" "$d/reproduce.py" report ;;
  *) echo "use check, verify or report" >&2; exit 2 ;;
esac
