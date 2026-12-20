#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TOPIC=revision-retention RUN=94dc823132e5a8c2
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
dir=runs/$RUN
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$PWD/$dir/.cache" TORCH_HOME="$PWD/$dir/.cache/torch" TMPDIR="$PWD/$dir/.cache"
mkdir -p "$TMPDIR"
run() { "$SCIENCE" -u "$dir/$1.py" "${@:2}"; }
build() { bash "$dir/build.sh"; }
studies=(main repeat earlier)
report() {
    cat "$dir/summary.txt"
    echo
    cat "$dir/plan.txt" "$dir/locks.txt"
    run report "${studies[@]}"
    run exchange report main
    run native report
    run calibrate report
    run carry report
    run recount report
    run dose report
    cat "$dir/cost.txt"
}
audit() {
    run smoke
    run trial prior main 0 2 1
    run trial live main 0 2 1
    run verify main quick
    run exchange main 2
    run carry prior 2
    run carry live 2
    run recount 2
    run dose 2
    run calibrate 1 32768
    report | diff -u "$dir/result.txt" -
}
case ${1:-report} in
  report) report ;;
  figure) run figure > "$dir/.cache/figure.html"; echo "$dir/.cache/figure.html" ;;
  audit) build; audit ;;
  primary)
    build; run smoke
    run trial prior main
    run trial live main
    run verify main full
    run exchange main ;;
  all)
    build; run train pilot
    run smoke
    run train 0 160
    run train pack 160
    for name in "${studies[@]}"; do run trial prior "$name"; done
    for name in "${studies[@]}"; do run trial live "$name"; done
    run verify main full
    run exchange main
    run native 160
    run calibrate 160 32768
    run carry prior 160
    run carry live 160
    run recount 160
    run dose 160
    audit ;;
  *) echo 'Choose report, figure, audit, primary or all' >&2; exit 2 ;;
esac
