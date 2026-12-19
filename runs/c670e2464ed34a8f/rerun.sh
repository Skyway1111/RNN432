#!/usr/bin/env bash
# From this checkout, with the protocol's SCIENCE interpreter.
set -eu
export RUN=c670e2464ed34a8f TOPIC=radial-growth
export RNN432_DB="${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}"
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
base="runs/$RUN"
mkdir -p "$base/_private"
export TMPDIR="$PWD/$base/_private"
export XDG_CACHE_HOME="$TMPDIR" TORCH_HOME="$TMPDIR" PYTHONPYCACHEPREFIX="$TMPDIR"
measure_radial() {
    local script="$1"
    shift
    /usr/bin/time -f "$script user %U sys %S elapsed %e KiB %M" "$SCIENCE" "$base/$script.py" "$@"
}

measure_radial trial
measure_radial study pre
measure_radial study forecast
for lo in 0 96 192
do
    test -s "$TMPDIR/held/forecast8192.npz"
    test -s "$TMPDIR/held/forecast2048.npz"
    measure_radial study post --lo "$lo" --hi "$((lo+96))"
done
measure_radial score --save
measure_radial check_train
measure_radial check_law
measure_radial verify
measure_radial sensitivity
measure_radial tail
for phase in pre post eval
do
    for lo in 0 32 64
    do
        if test "$phase" = pre
        then
            test -s "$TMPDIR/held/paired.npz"
        else
            check=pre
            if test "$phase" = eval
            then
                check=post
            fi
            test -s "$TMPDIR/transfer/${check}_16_10_$((2304000+lo)).npz"
        fi
        measure_radial bridge_run "$phase" --lo "$lo" --hi "$((lo+32))"
    done
    if test "$phase" != eval
    then
        measure_radial competition "$phase"
    fi
done
measure_radial bridge_score --save
measure_radial partition_score --save
measure_radial check_bridge --replay
measure_radial switch
measure_radial temperature_run pre
measure_radial assignment pre
test -s "$TMPDIR/temperature/forecast8192.npz"
measure_radial temperature_run post
test -s "$TMPDIR/temperature/allocation8192.npz"
measure_radial assignment post
measure_radial temperature_run report
measure_radial assignment report
test -s "$TMPDIR/transfer/transfer.npz"
measure_radial dose run
measure_radial dose report
measure_radial check_dose
measure_radial steer pre
test -s "$TMPDIR/transfer/steer_pre.npz"
measure_radial steer post
measure_radial steer report
measure_radial check_steer
measure_radial anchor
measure_radial quick --generated
