#!/usr/bin/env bash
# Run from the checkout root. The default replays all tests from committed states.
set -euo pipefail
dir=$(realpath "$(dirname "$0")")
export RUN=ab89260d23abe049 TOPIC=record-saturation
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE="${SCIENCE:-$common/science/bin/python}" RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$dir/.cache" TORCH_HOME="$dir/.cache/torch"
mkdir -p "$dir/.cache"
function run_test() {
    local file=$1
    shift
    "$SCIENCE" -u "$dir/$file.py" "$@"
}
function capture() {
    local label=$1
    shift
    run_test "$@" | tee "$dir/.cache/$label"
}
printf 'Run %s base 9432701a12760689a49864a5e2aecd288c1c3e18\n' "$RUN"
"$SCIENCE" -c 'import platform,numpy,scipy,torch; print("CPU",platform.python_version(),"numpy",numpy.__version__,"scipy",scipy.__version__,"torch",torch.__version__)'
echo 'ARC zoo and example. Reversal-teaching archive 6b57daa18114c821a62b16ea5f80670f62a559ee, natural N, final projection T, ninth projection C. Test starts 813016..63.'
sha256sum data/{models,checkpoints}.npz "runs/$RUN/fresh.npz"
run_test replay --smoke >/dev/null
run_test replay
run_test train smoke
if [[ ${1:-saved} == train ]]; then
    bash "$dir/pair.sh" mid 937000 937037
    run_test fresh mid --new
    bash "$dir/pair.sh" end 937000 937037
    "$SCIENCE" - "$dir" <<'PY'
import numpy as np,sys
sys.path.insert(0,sys.argv[1])
from fresh import saved, FILE
with np.load(FILE) as f:
    for phase in ('mid','end'):
        np.testing.assert_array_equal(saved(phase),f[phase])
print('Every retrained midpoint and endpoint matches')
PY
fi
run_test checks --heldout
capture forecast forecast
sha256sum "$dir/.cache/forecast"
run_test causal N64
run_test causal zoo
if [[ ${1:-saved} != cached ]]; then
    run_test causal N4 N8 N16 N32 N128 T64 C64 NN NT NC TN CN TT
    run_test history
    run_test controls
    run_test veto
    run_test iid
    run_test iid --repeat
fi
run_test report
run_test block
echo 'Independent CPU replication. Same architecture and scheduler, seeds 937000..37, minibatches seed+1000000.'
run_test fresh mid
run_test fresh forecast
run_test fresh score
