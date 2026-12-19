#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=runs/d59f58ec7b35bf6b
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache" TORCH_HOME="$PWD/$d/.cache/torch" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$d/.cache"
bash "$d/build.sh"
"$SCIENCE" "$d/check.py"
case "${1:-check}" in
  check) sha256sum -c "$d/SHA256"; exit ;;
  all)
    for k in freeze fixed steer rank scalar transfer full channel variant; do
        "$SCIENCE" "$d/acquire.py" held "$k"
    done
    for ((i=0; i<96; i+=8)); do "$SCIENCE" "$d/acquire.py" held normal "$i" 8; done
    ;;
  *) exit 2 ;;
esac
"$SCIENCE" "$d/gates.py" held
"$SCIENCE" "$d/structured.py" held
"$SCIENCE" "$d/feasible.py" held fixed P,Q,N,NP,NQ
"$SCIENCE" "$d/feasible.py" held 16384 P,Q,N,NP,NQ
"$SCIENCE" "$d/finalize.py"
"$SCIENCE" "$d/panels.py" held
"$SCIENCE" "$d/audit.py" held replay entrance pulse channels ordinary
for f in gates structure external exactfixedPQNNPNQ exact16384PQNNPNQ; do
    cmp "$d/$f.npz" "$d/.cache/held/$f.npz"
done
