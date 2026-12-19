#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$0")
export RNN432_DB=${RNN432_DB:-"$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3"}
export SCIENCE=${SCIENCE:-"$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"}
export TOPIC=gap-bias RUN=cd622103c1d7747d
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTHONPATH=.:"$R":"$R/.cache":"$R/.cache/old" PYTHONDONTWRITEBYTECODE=1
export RUN_OUT=${RUN_OUT:-"$R/.cache/replay"}
mkdir -p "$RUN_OUT"
export TMPDIR="$(realpath "$RUN_OUT")"
export XDG_CACHE_HOME="$TMPDIR/cache"
bash "$R/setup.sh"
invoke() {
    local file=$1
    shift
    "$SCIENCE" "$R/$file.py" "$@"
}
case ${1:-quick} in
    dev)
        invoke forecast dev 8
        invoke cost_dev 1
        invoke timing dev
        invoke compare_time dev
        invoke observe dev
        invoke conditional dev
        invoke report dev
        invoke decide
        exit
        ;;
    quick)
        cp "$R"/*.npz "$RUN_OUT"
        ;;
    full)
        invoke select_rule 48 128
        cp "$R/.cache/select-48-128.npz" "$RUN_OUT/selection.npz"
        invoke forecast {0..8}
        invoke timing run {0..8}
        invoke timing verify 1 2
        invoke compare_time
        invoke observe rate {0..8}
        invoke observe repeat 1 2
        invoke conditional 1 2
        invoke audit
        invoke cost_dev 64
        ;;
    *)
        echo 'Use quick, dev or full' >&2
        exit 2
        ;;
esac
invoke verify
invoke postcheck
invoke report
invoke decide
if [[ ${1:-quick} == quick ]]; then
    for file in "$R"/*.tsv; do
        cmp "$file" "$RUN_OUT/${file##*/}"
    done
    echo "All saved TSVs match the replay"
fi
