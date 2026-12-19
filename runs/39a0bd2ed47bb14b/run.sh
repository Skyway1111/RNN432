#!/usr/bin/env bash
# Read-only CPU audit from this checkout or fresh offline replay in a clean checkout.
set -euo pipefail
d="$(dirname "$0")"
cd "$d/../.."
export TOPIC=inhibition-formation RUN=39a0bd2ed47bb14b
d="runs/$RUN"
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/$d/.cache"
if [[ ${1:-audit} == audit ]]; then
    "$SCIENCE" "$d/verify.py" "${2:-sample}"
    "$SCIENCE" "$d/report.py"
    "$SCIENCE" "$d/landmark.py" report
    "$SCIENCE" "$d/reopen.py" report
    "$SCIENCE" "$d/challenge.py"
    "$SCIENCE" "$d/overlap.py"
    "$SCIENCE" "$d/formation.py"
    "$SCIENCE" "$d/lineage.py" report
    "$SCIENCE" "$d/aperture.py" report
    "$SCIENCE" "$d/cap.py" report
    "$SCIENCE" "$d/reset.py" report
    "$SCIENCE" "$d/regrow.py" report
    "$SCIENCE" "$d/signed.py" report
    "$SCIENCE" "$d/exact.py" report
    "$SCIENCE" "$d/early.py" report
    "$SCIENCE" "$d/graft.py" report
    for path in "$d"/ie*.npz; do
        step=${path##*/ie}
        "$SCIENCE" "$d/legacy.py" report "${step%.npz}"
    done
    exit
fi
[[ $1 == regenerate ]]
: "${RNN432_DB:?set absolute db for GPU lock}"
[[ $RNN432_DB == /* && -f $RNN432_DB && ! -e "$d/.cache" ]]
cpu() { bash "$d/job.sh" cpu "$@"; }
gpu() { bash "$d/job.sh" gpu "$@"; }
cpu check train check
gpu pilot train pilot
gpu stock archive_cut 64
cpu dev acquire dev
gpu smoke acquire smoke,0,8
gpu dev_train acquire archive,813000,64
cpu dev_scores freeze dev
cpu ridge freeze check
gpu prefix acquire prefix,1700000,1280
cpu freeze freeze freeze
cpu near near freeze
cpu prefix_scores score 1700000 1280 prefix
cpu prefix_pack pack prefix
cpu lineage_check lineage check
cpu lineage_freeze lineage freeze
for i in 1700000 1700320 1700640 1700960; do
    gpu "training_$i" acquire "active,$i,320"
done
cpu landmark landmark freeze
cpu reopen_check reopen check
cpu reopen reopen freeze
gpu repeat acquire repeat,1700000,1280
for i in 1700000 1700320 1700640 1700960; do
    gpu "release_$i" acquire "release,$i,320"
done
cpu streams verify streams
cpu score_check score check
cpu scores score 1700000 1280 active release
cpu pack pack active release
cpu aperture_check aperture check
cpu aperture aperture collect
cpu graft_check graft check
cpu graft graft collect
cpu signed_check signed check
cpu signed signed collect
cpu exact_check exact check
cpu exact exact collect 2048
n=$("$SCIENCE" -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["sites"]))' "$d/earlycut.npz")
cpu early_check early check
gpu early_cut early earlycut "$n"
cpu early_freeze early freeze "$n"
gpu early_fork early earlyfork "$n"
cpu early_score early score
n=$("$SCIENCE" -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["w"]))' "$d/cap.npz")
cpu cap_check cap check
gpu cap_train cap train "$n"
cpu cap_score cap score "$n"
n=$("$SCIENCE" -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["w"]))' "$d/reset.npz")
cpu reset_check reset check
cpu regrow_check regrow check
cpu regrow_freeze regrow freeze
gpu reset_train reset train "$n"
cpu reset_score reset score "$n"
gpu ie_check legacy check
for path in "$d"/ie*.npz; do
    step=${path##*/ie}
    gpu "ie${step%.npz}" legacy "${step%.npz}"
done
bash "$d/run.sh" audit full
