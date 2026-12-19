#!/bin/bash
# Run from the checkout. Default reuses the committed FP32 trajectories.
set -euo pipefail
r=$(cd "$(dirname "$0")" && pwd)
cd "$r/../.."
export TOPIC=gate-rhythm RUN=c6cbe77dbe352517
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. PYTHONHASHSEED=0
export XDG_CACHE_HOME="$r/.cache" XDG_CONFIG_HOME="$r/.cache" TMPDIR="$r/.cache"
mkdir -p "$TMPDIR"
: "${SCIENCE:?Set the protocol interpreter}"
"$SCIENCE" "$r/check.py"
case "${1:-score}" in
    train)
        "$SCIENCE" "$r/train.py" check
        "$SCIENCE" "$r/train.py" 0 80
        "$SCIENCE" "$r/repair.py" 80 112
        "$SCIENCE" - "$r" <<'PY'
from pathlib import Path
import numpy as np
import sys
r=Path(sys.argv[1])
for file,ids in [("ordinary.npz",range(80)),("repair.npz",range(80,112))]:
    with np.load(r/file) as z:
        for i in ids:
            np.testing.assert_array_equal(z[str(1860000+i)],np.load(r/".cache"/f"w{i}.npy"))
print("All stored weights reproduced.")
PY
        ;;
    archive)
        "$SCIENCE" "$r/assay.py" 0 5 --dev
        "$SCIENCE" "$r/report.py" --dev
        "$SCIENCE" "$r/verify.py" --dev
        "$SCIENCE" "$r/capacity.py" --dev
        "$SCIENCE" "$r/event.py" --dev
        "$SCIENCE" "$r/examples.py" --dev
        "$SCIENCE" "$r/robust.py" --dev
        "$SCIENCE" "$r/repair.py" --dev
        "$SCIENCE" "$r/repair_check.py" --dev
        "$SCIENCE" "$r/advance.py" --dev
        ;;
    pilot)
        for script in pilot ranks_dev pair_dev lag_dev repair_dev; do
            PYTHONPATH=".:$r" "$SCIENCE" "$r/development/$script.py"
        done
        ;;
    quick)
        "$SCIENCE" - "$r" <<'PY'
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from verify import generate, audit
x=generate(8192,False,True)
totals={}
with np.load(Path(sys.argv[1])/"ordinary.npz") as z:
    for i in range(80):
        for key,val in audit(z[str(1860000+i)][2],x).items():
            totals[key]=totals.get(key,0)+val
for key,(num,den) in totals.items():
    print("repeat",key,f"{num/den:.6f}",num,den)
PY
        "$SCIENCE" "$r/repair_check.py"
        ;;
    score)
        "$SCIENCE" "$r/assay.py" 0 80
        "$SCIENCE" "$r/report.py"
        "$SCIENCE" "$r/verify.py"
        "$SCIENCE" "$r/capacity.py"
        "$SCIENCE" "$r/event.py"
        "$SCIENCE" "$r/examples.py"
        "$SCIENCE" "$r/robust.py"
        "$SCIENCE" "$r/advance.py"
        "$SCIENCE" "$r/repair.py"
        "$SCIENCE" "$r/repair_check.py"
        "$SCIENCE" "$r/labels.py"
        ;;
    *) echo "usage: bash $r/replay.sh [quick|score|train|archive|pilot]" >&2; exit 2 ;;
esac
