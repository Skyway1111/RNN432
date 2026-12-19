#!/usr/bin/env bash
set -euo pipefail
d="$(realpath "$(dirname "$0")")"
cd "$d/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$d/.cache" XDG_CACHE_HOME="$d/.cache" PYTHONDONTWRITEBYTECODE=1
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
b="$TMPDIR/parent/runs/cd622103c1d7747d"
export PYTHONPATH=".:$d:$b:$b/.cache:$b/.cache/old"
mode=${1:-quick}
export RUN_OUT="$TMPDIR/replay-$mode"
mkdir -p "$RUN_OUT"
run() { local name=$1; shift; "$SCIENCE" "$d/$name.py" "$@"; }
bash "$d/setup.sh"
run fresh 5d898aa0cfbc41c86d359ab0990105d0d13556c5
run audit
case "$mode" in
    quick)
        cp "$d"/*.npz "$RUN_OUT/"
        ;;
    full)
        run pick real {0..8}
        run shortlist real {0..3}
        run acquire 0 {0..16}
        run factors real {0..11}
        run grid_swap real {0..16}
        run elapsed real {0..16}
        run challenge real {0..16}
        run rate real rate {0..16}
        run rate real repeat {0..16}
        run conditional_test real {0..16}
        run direct_check real {0..16}
        run gauge real {0..16}
        ;;
    dev)
        run acquire 2 0 12 15
        run factors dev 0
        run grid_swap dev 0 12 15
        run elapsed dev 0 12 15
        run challenge dev 0
        run rate dev rate 0 12 15
        run rate dev repeat 0 12 15
        run conditional_test dev 0 12 15
        run direct_check dev 0 12 15
        run gauge dev 0 12 15
        ;;
    *) echo 'Expected quick, full or dev' >&2; exit 2 ;;
esac
run report "$mode"
run challenge summary "$mode"
run direct_check summary "$mode"
if [[ $mode != dev ]]; then
    run challenge spot "$mode"
    run influence
    run gauge summary
    make -s -C "$d" .cache/trace.so
    run extreme
fi
run verify "$mode"
run decision | tee "$RUN_OUT/decision.txt"
if [[ $mode == quick ]]; then
    cmp "$d/decision.txt" "$RUN_OUT/decision.txt"
    for f in risk joint broader clock challenge paired direct influence gauge extreme trace; do
        cmp "$d/$f.tsv" "$RUN_OUT/$f.tsv"
    done
fi
