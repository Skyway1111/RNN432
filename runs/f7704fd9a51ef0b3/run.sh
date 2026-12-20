#!/usr/bin/env bash
# Run from the repository root. The audit needs only the committed reduction.
set -eu
r=$(dirname "$0")
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/$r/.tmp" XDG_CACHE_HOME="$PWD/$r/.cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
: "${SCIENCE:?Use the protocol interpreter}"
execute() {
  local script="$1"
  shift
  "$SCIENCE" -u "$r/$script.py" "$@"
}
case "${1:-audit}" in
  audit) execute report ;;
  all)
    execute paths check
    execute design check
    execute adjust check
    execute paths dev
    execute design dev FUCQ 24
    execute inspect_dev
    execute robust
    execute diagnose
    execute design test UFCQ 104
    execute behavior check
    execute behavior dev 1FUCQ
    execute behavior test UFCQ
    execute behavior law
    execute smoke
    execute adjust generate
    execute weights seal
    execute seal check
    execute uncertainty fit
    execute package
    execute wrong select
    execute alternatives check
    execute alternatives generate
    execute paths test 104 1
    execute paths test 104 2
    execute behavior test 12
    execute score
    execute diagnostic
    execute reliability
    execute crossover check
    execute crossover run
    execute uncertainty score
    execute wrong score
    execute alternatives score
    execute verify
    execute report ;;
  *) echo "expected audit or all" >&2; exit 2 ;;
esac
