#!/bin/bash
# From the checkout root with SCIENCE set to the protocol interpreter.
set -euo pipefail
export WORK="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH=".:$WORK" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TMPDIR="$WORK/tmp" XDG_CACHE_HOME="$WORK/cache" TORCH_HOME="$WORK/cache/torch"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
run_study_module() { "$SCIENCE" "$WORK/$1.py" "${@:2}"; }
case "${1:-report}" in
  report)
    run_study_module report
    run_study_module independent
    exit
    ;;
  order) bash "$WORK/build.sh"; run_study_module order "$2"; exit ;;
  check) n=2; d=2 ;;
  all) n=96; d=20 ;;
  *) echo 'usage: run.sh [report|order SEED|check|all]' >&2; exit 2 ;;
esac
bash "$WORK/build.sh"
run_study_module preflight
run_study_module preflight 5600000 "$((5600000+n))"
run_study_module preflight 5604000 5604016
run_study_module design "$n" "$d" | tee "$WORK/cache/rebuilt.log"
run_study_module seal "$WORK/cache/rebuilt.log"
"$SCIENCE" - "$n" <<'PY'
import sys,json
from common import cache,root
n=int(sys.argv[1])
truth=json.loads((root/'seal.json').read_text())
replay=json.loads((cache/'seal.json').read_text())
for k in ['global',*map(str,range(n))]:
    assert replay[k]==truth[k],k
if n==96: assert truth==replay
print('designs verified',n)
PY
run_study_module check_live
if [[ $1 == all ]]; then
  c=$("$SCIENCE" -c "import numpy as np; from common import root; print(len(np.load(root/'raw.npz')['extra_hits']))")
  run_study_module live main 0 "$n" 100000
  run_study_module live extra 0 "$c" 100000
  "$SCIENCE" - "$c" <<'PY'
import numpy as np,sys
from common import root,cache
from collect import bundle
from transfer import transfer
from dose import predict
from tangent import tangent
from order import archive
from choices import choices
bundle(96,int(sys.argv[1]),cache/'raw.npz')
transfer(cache/'transfer.npz')
predict(cache/'dose.npz')
tangent(cache/'tangent.npz')
archive(cache/'forecasts.npz')
choices(cache/'choices.npz')
for file in ['raw.npz','transfer.npz','dose.npz','tangent.npz','forecasts.npz','choices.npz']:
    original=np.load(root/file)
    copy=np.load(cache/file)
    assert set(copy)==set(original)
    for key in original:
        np.testing.assert_array_equal(original[key],copy[key])
    print('exact',file)
PY
  run_study_module independent float64
else
  run_study_module independent
fi
run_study_module replay
run_study_module report
