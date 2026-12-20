#!/usr/bin/env bash
# Start from the experiment checkout with SCIENCE set as in swarm/README.md.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/../.."
: "${SCIENCE:?Set SCIENCE to the protocol Python}"
run() { bash "$root/meter.sh" "$@"; }
check_forecast() {
    # Undo the one-character report escape in memory to verify the preregistered source.
    local original
    original=$(sed 's/95%% bands/95% bands/' "$root/primary.py" | sha256sum | cut -d' ' -f1)
    grep -Fxq "$original  runs/$(basename "$root")/primary.py" "$root/seal.sha256"
    grep -v '/primary.py$' "$root/seal.sha256" | sha256sum --quiet -c -
    echo "Forecast manifest verified"
}
case "${1:-audit}" in
  all)
    run smoke smoke.py
    run normal-check normal.py
    run pilot-sim paths.py pilot sim 500 8 4096
    run pilot-real paths.py pilot 1 500 8 4096
    run pilot-score pilot.py
    run dev-sim paths.py dev sim 500 24 32768
    run dev-real paths.py dev 1 500 24 32768
    run target-check targets.py check
    run calib fit.py dev
    run preflight preflight.py
    run noise noise.py
    run held-sim paths.py test sim 0 96 32768
    run controls controls.py run
    run variance variance.py run
    run predict fit.py held
    run standalone replay.py forecast
    check_forecast
    run history-forecast history.py forecast
    run order-forecast order.py forecast
    run repanel-forecast repanel.py forecast
    run sibling-1 targets.py 1
    run sibling-2 targets.py 2
    run scoring score.py
    run consensus consensus.py
    run history-score history.py score
    run order-score order.py score
    run repanel-score repanel.py score
    run replay replay.py target
    run transfer-forecast transfer.py forecast
    run transfer-score transfer.py score
    ;;
  audit) ;;
  seal) check_forecast; exit ;;
  report) run report report.py; exit ;;
  *) echo "usage: bash $0 [audit|report|all|seal]" >&2; exit 1 ;;
esac
(cd "$root" && sha256sum -c evidence.sha256)
run report report.py
run verify verify.py
