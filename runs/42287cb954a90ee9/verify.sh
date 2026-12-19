#!/bin/bash
# From the RNN432 root, with SCIENCE as in swarm/README.md.
set -euo pipefail
archive="$(cd "$(dirname "$0")" && pwd)"
cd "$archive/../.."
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
: "${SCIENCE:?Set SCIENCE to the protocol interpreter}"
mkdir -p "$archive/.cache"
dir="$archive"
phase="${1:-check}"
if [[ "$phase" == full ]]; then
    dir="$(mktemp -d "$archive/.cache/recheck.XXXXXXXX")"
    cp "$archive/"{*.py,*.cpp,build.sh,plan.txt,p6.txt,p7.txt,p8.txt} "$dir"
fi
mkdir -p "$dir/.cache"
export TMPDIR="$dir/.cache" XDG_CACHE_HOME="$dir/.cache"
execute() { local module="$1"; shift; "$SCIENCE" "$dir/$module.py" "$@" --held; }
seal() {
    (cd "$dir" && sha256sum plan.txt p6.txt build.sh common.py train.cpp acquire.py moments.cpp law.py forecast.py \
        bursts.cpp bursts.py wedge.cpp wedge.py precision.py score.py cut.npz forecast.npz bursts.npz wedge-cut.npz > seal.txt)
}
if [[ "$phase" == lock ]]; then
    [[ ! -f "$dir/forecast.npz" || -f "$dir/future.npz" || -f "$dir/seal.txt" ]] && exit 1
    seal
    exit 0
fi
(cd "$archive" && sha256sum -c seal.txt memory-seal.txt transfer-seal.txt outcomes.sha256)
if [[ "$phase" == scores ]]; then
    bash "$dir/build.sh" train
else
    bash "$dir/build.sh" train moments bursts wedge
fi
if [[ "$phase" == full ]]; then
    execute acquire prefix
    execute forecast
    execute bursts --rep 24
    execute wedge pre
    execute memory pre
    execute transfer pre
    seal
    execute acquire post
    execute wedge post
    execute precision post
    execute memory post
    execute transfer post
    "$SCIENCE" - "$archive" "$dir" <<'PY'
import sys
from pathlib import Path
import numpy as np
base,check=map(Path,sys.argv[1:])
for path in sorted(base.glob('*.npz')):
    with np.load(path) as a,np.load(check/path.name) as b:
        assert a.files==b.files
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
    print('identical',path.name)
PY
fi
execute score
execute wedge score
execute precision score
execute memory score
execute transfer score
if [[ "$phase" == scores ]]; then exit 0; fi
execute wedge test
execute check_law --n 12
execute check_prefix
execute check_training --n 6
execute replay --n 3
execute audit
execute diagnostics
