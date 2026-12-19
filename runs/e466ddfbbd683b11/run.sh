#!/usr/bin/env bash
# Linux AVX512, glibc with libmvec, protocol SCIENCE Python. Run from repository root.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=e466ddfbbd683b11 TOPIC=triple-receiver
D=runs/$RUN
: "${SCIENCE:=$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export SCIENCE PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/$D/.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch"
study_python() { "$SCIENCE" -u "$D/$1.py" "${@:2}"; }
bash "$D/build.sh"
case "${1:-audit}" in
  summary)
    study_python report --primary
    ;;
  audit)
    study_python check
    study_python study replay 0
    study_python score 0 1 verify
    study_python paired check
    study_python paired replay
    study_python rival replay
    study_python verify
    study_python report
    study_python acute
    study_python crossing report
    study_python paired_report
    study_python stock report
    study_python choice_check report
    study_python rival report
    ;;
  recount)
    study_python score 0 1 verify
    study_python score 1 160 verify
    study_python report
    study_python paired_report
    ;;
  full)
    study_python check
    study_python paired check
    for stage in prefix primary transfer; do
        n=160
        if [ "$stage" = transfer ]; then n=96; fi
        study_python study "$stage" 0 1
        study_python study "$stage" 1 "$n"
        study_python study combine "$stage"
    done
    study_python score 0 1
    study_python score 1 160
    study_python score merge
    study_python acute --run
    study_python crossing 0 1
    study_python crossing 1 160
    study_python crossing merge
    for stage in predict test; do
        study_python paired "$stage" 0 1
        study_python paired "$stage" 1 128
        study_python paired merge "$stage"
    done
    study_python stock 0 1
    study_python stock 1 32
    study_python stock merge
    study_python choice_check pilot
    study_python choice_check run
    study_python rival 0 1
    study_python rival 1 128
    study_python rival merge
    study_python verify
    study_python report
    study_python acute
    study_python crossing report
    study_python paired_report
    study_python stock report
    study_python choice_check report
    study_python rival report
    ;;
  *) echo "usage: bash $D/run.sh {summary|audit|recount|full}" >&2; exit 2;;
esac

