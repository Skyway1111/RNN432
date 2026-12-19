#!/usr/bin/env bash
# Run in a checkout of the pinned commit. All scratch products stay private.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export TOPIC=order-crossover RUN=66af28218393e3a9
r="runs/$RUN"
gitdir=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE=${SCIENCE:-"$gitdir/science/bin/python"} RNN432_DB=${RNN432_DB:-"$gitdir/rnn432.sqlite3"}
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$r/.tmp/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/$r/.tmp/cache/torch" STOCK=0
mkdir -p "$r/.tmp"
science() { "$SCIENCE" "$r/$1.py" "${@:2}"; }
summarize() {
  science report "$1/metrics.npz"
  science contrast "$1"
  science common summary "$1/common.npz"
  science stress "$1/metrics.npz"
  science repeat summary "$1/individual.npz"
  science chart "$1/metrics.npz" > "$r/.tmp/view.html"
}
if [[ ${1:-} == --summary ]]; then
  summarize "$r"
  exit
fi
sh "$r/build.sh"
science exact
science check
science noise pilot
science common pilot 1 32
science forces freeze 1670000 14 16 8
science forces freeze 1670014 14 16 8
science forces replay 1670000 1 16 8
science noise 28
STOCK=1 science learn train all 1670000 1 512
science learn replay all 1670000 1 512
science learn train all 1670001 27 512
science common train 28 512
science common replay 1 512
science repeat pilot
science repeat forecast 1671000 128
science repeat train 1671000 128
science repeat replay 1671000 1
science repeat rivals
science decide eval 1670000 28
science decide recount 1670000 1
science metrics 28
science verify 28
science exception
science common score 28 512 > "$r/.tmp/common.txt"
summarize "$r/.tmp"
"$SCIENCE" - "$r" <<'PY'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
for k in ('metrics.npz','noise.npz','common.npz','individual.npz'):
    with np.load(root/k) as ref, np.load(root/'.tmp'/k) as replay:
        for key in ref.files:
            np.testing.assert_array_equal(ref[key],replay[key])
print('Full replay agrees with committed sufficient statistics.')
PY
