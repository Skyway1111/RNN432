#!/bin/bash
# report reuses only committed files. train replays the science in a fresh GPU allocation.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=2231b09a2ca17ca1 TOPIC=paired-ranks
d=runs/$RUN
common=$(git rev-parse --path-format=absolute --git-common-dir)
export SCIENCE="${SCIENCE:-$common/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$common/rnn432.sqlite3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/$d/.cache" TMPDIR="$PWD/$d/.cache/tmp"
mkdir -p "$TMPDIR"
if [[ ${1:-report} == report ]]; then
    (cd "$d" && sha256sum --quiet -c arrays.sha256)
    exec "$SCIENCE" "$d/report.py" "${@:2}"
fi
if [[ $1 == verify ]]; then
    (cd "$d" && sha256sum --quiet -c arrays.sha256)
    "$SCIENCE" "$d/independent.py"
    "$SCIENCE" "$d/interventions.py" terminal
    "$SCIENCE" "$d/interventions.py" outcomes
    "$SCIENCE" "$d/interventions.py" "${2:-release}"
    "$SCIENCE" "$d/figure.py" verify
    "$SCIENCE" "$d/three.py" gate
    "$SCIENCE" "$d/three.py" check
    "$SCIENCE" "$d/small.py" verify
    exec "$SCIENCE" "$d/path_check.py" report
fi
if [[ $1 != train ]]; then echo 'choose report, verify, or train' >&2; exit 2; fi
# Counts reflect the full groups actually acquired.
partners=128
correlation=512
job=0
function execute_job() {
    job=$((job+1))
    bash "$d/job.sh" "$1" "replay-$$-$job" "${@:2}"
}
function run_cpu() { execute_job cpu "$@"; }
function run_gpu() { execute_job gpu "$@"; }
run_cpu small dev
run_cpu small forecast
run_cpu small post
run_cpu small repeat
run_cpu audit_two 4096
run_cpu roundoff 8
run_cpu residual check
run_cpu residual forecast
run_cpu residual observe
run_cpu three gate
run_cpu three check
run_cpu three predict
run_cpu three primary
run_cpu three repeat
run_gpu check gpu
run_gpu check pilot 32 65536
run_gpu speed
run_gpu cohort audit
run_gpu birth audit
run_gpu birth held
run_cpu assay forecast 0 512
run_cpu assay forecast 0 128 repeat
for g in 0 128 256 384; do run_gpu cohort main "$g" "$((g+128))"; done
run_cpu response cut
run_cpu orbits freeze 0 64
run_cpu orbits freeze 64 128
run_cpu geometry held
run_gpu response observe
run_gpu response repeat
run_cpu tangent held
run_cpu spacings held
run_gpu cohort select 0 512
run_gpu held_checks
for arm in main select; do
    run_cpu collate "$arm" end
    run_cpu assay "$arm" 0 512
    run_cpu assay "$arm" 0 128 repeat
    run_cpu collate "$arm" run
    run_cpu collate "$arm" repeat
done
run_cpu independent
run_cpu work score
run_cpu routes held
run_cpu crossing run
run_cpu crossing repeat
run_cpu crossover forecast
run_gpu crossover held 0 256
run_gpu crossover held 256 512
run_cpu crossover score
run_cpu crossover repeat
run_cpu window_function score
run_cpu late_report forecast
for g in 0 64 128; do run_gpu late train "$g"; done
run_cpu late_report score 192
run_cpu late_report repeat
run_gpu release train
run_cpu release score
run_cpu interventions all
run_cpu delay score
run_cpu delay repeat
run_gpu path_check record
run_cpu path_check compare
run_gpu partner pilot
run_gpu partner forecast "$partners"
run_cpu partner select
run_gpu partner train
run_cpu partner observe
run_cpu correlation forecast
run_gpu correlation pilot
run_gpu correlation train 0 256
run_gpu correlation train 256 "$correlation"
run_cpu correlation_report score "$correlation"
run_cpu correlation_report repeat 128
run_gpu shuffle pilot
run_gpu shuffle train 64
run_cpu shuffle score 64
exec "$SCIENCE" "$d/report.py"
