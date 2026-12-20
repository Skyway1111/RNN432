#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=721a3e8d2fa47050 TOPIC=momentum-reversal
D=runs/$RUN
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export TMPDIR="$PWD/$D/.cache" XDG_CACHE_HOME="$PWD/$D/.cache" TORCH_HOME="$PWD/$D/.cache/torch"
mkdir -p "$TMPDIR"
build() {
    local parent=cffbc59bef256dedfa43c5351f4c47813f3e84e6:runs/94dc823132e5a8c2
    for file in common.py train.py design.py verify.py score.py score.cpp; do
        git show "$parent/$file" | sed -e 's/549\([0-9]\{4\}\)/553\1/g' -e 's/^HOME = Path(__file__).resolve().parent$/&.parent/' > "$TMPDIR/$file"
    done
    g++ -std=c++20 -O3 -Wall -Wextra -march=native -ffp-contract=off -fPIC -shared "$D/check.cpp" -o "$TMPDIR/check.so"
    mv "$TMPDIR/score.py" "$TMPDIR/hardscore.py"
    git show 76a40aa48e423c0d8aab651fbaa57764c99c4880:runs/cec5c30a125d057e/trainer.cpp > "$TMPDIR/trainer.cpp"
    g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -fno-strict-aliasing \
        -Wall -Wextra -Wno-uninitialized -fPIC -shared "$TMPDIR/trainer.cpp" -o "$TMPDIR/trainer.so" -lmvec
    g++ -std=c++20 -Wall -Wextra -O3 -march=native -ffp-contract=off -fPIC -shared "$TMPDIR/score.cpp" -o "$TMPDIR/score.so"
}
train() { "$SCIENCE" -u "$TMPDIR/train.py" "$@"; }
run() { "$SCIENCE" -u "$D/$1.py" "${@:2}"; }
report() {
    cat "$D/summary.txt" "$D/plan.txt" "$D/locks.txt"
    run report
    cat "$D/cost.txt"
}
audit() {
    train pilot
    run locks | diff -u "$D/locks.txt" -
    for study in main earlier; do
        run experiment prior "$study" 2
        run experiment live "$study" 2
    done
    run audit 2
    run action 2
    run cross 2 2
    run tail 1 2
    report | diff -u "$D/result.txt" -
    echo 'Replays and independent checks passed.'
}
case ${1:-report} in
    build) build ;;
    train) train "${@:2}" ;;
    figure) [[ -e "$TMPDIR/hardscore.py" ]] || build; run figure > "$TMPDIR/figure.html"; echo "$TMPDIR/figure.html" ;;
    report) [[ -e "$TMPDIR/hardscore.py" ]] || build; report ;;
    audit) build; audit ;;
    all)
        build
        train pilot
        train 0 160
        train pack 160
        run audit smoke
        for study in main earlier; do run experiment prior "$study"; done
        run locks | diff -u "$D/locks.txt" -
        for study in main earlier; do run experiment live "$study"; done
        run audit 160
        run action 160
        run cross 3 160
        run tail 2 160
        audit ;;
    *) echo 'Choose report, figure, audit, or all' >&2; exit 2 ;;
esac
