#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUN=21f0308002648ada TOPIC=fourth-threat
export SCIENCE="${SCIENCE:-$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python}"
export RNN432_DB="${RNN432_DB:-$(git rev-parse --path-format=absolute --git-common-dir)/rnn432.sqlite3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. CUDA_VISIBLE_DEVICES=''
d="$PWD/runs/$RUN"
mkdir -p "$d/.cache"
export XDG_CACHE_HOME="$d/.cache" TMPDIR="$d/.cache" TORCH_HOME="$d/.cache/torch"
measure() {
  /usr/bin/time -a -o "$d/meter.log" -f "%U %S %e %M %x $*" "$SCIENCE" -u "$d/$1.py" "${@:2}"
}
summary() {
  measure report
  measure challenge report
  measure hidden_report
  measure exposure report
  measure gates report
  measure anchor report
  measure timing report
  measure budget report
}
validate() {
  measure verify
  measure gates pilot
  measure masked pilot
  measure challenge pilot
  measure exposure pilot
  measure anchor pilot
  measure timing pilot
}
reproduce() {
  measure train pilot
  measure probe pilot
  measure radius pilot
  measure budget pilot
  measure masked pilot
  measure exposure pilot
  measure anchor pilot
  measure timing pilot
  measure gates pilot
  measure challenge pilot
  for i in 0 32 64 96 128 160; do measure train "$i" "$((i+32))"; done
  for i in 0 48 96 144; do
    for group in open transfer; do
      measure probe "$group" "$i" "$((i+48))"
      measure masked "$group" "$i" "$((i+48))" 8
    done
    measure radius "$i" "$((i+48))" 4
    measure challenge "$i" "$((i+48))" 16
    measure gates "$i" "$((i+48))" 8
    measure anchor "$i" "$((i+48))" 8
    measure timing "$i" "$((i+48))" 8192
    measure budget sample "$i" "$((i+48))"
  done
  measure exposure fit 2
  for i in 0 48 96 144; do
    measure exposure test "$i" "$((i+48))" 16
    measure budget reference "$i" "$((i+48))"
  done
}
case "${1:-report}" in
  report) summary ;;
  verify) (cd "$d" && sha256sum --quiet --check evidence.sha256); validate ;;
  all) reproduce; summary ;;
  *) measure "$@" ;;
esac
