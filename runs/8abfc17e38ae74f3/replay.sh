#!/bin/bash
# Run from a checkout with the protocol environment. quick uses committed observations.
set -euo pipefail
cd "$(dirname "$0")/../.."
here="runs/8abfc17e38ae74f3"
measure() { bash "$here/run.sh" "$@"; }
(cd "$here"; sha256sum --quiet -c frozen.sha256)
case "${1:-quick}" in
all)
    measure train 500 524
    measure tick
    measure features dev
    measure risk dev
    measure collect prefix 0 144
    measure virtual 0 144
    measure features held
    measure risk
    measure seal
    measure collect normal 0 57
    measure collect branch 0 28
    measure bound extra
    measure bound save
    ;;
quick)
    (cd "$here"; sha256sum --quiet -c observations.sha256)
    measure bound
    ;;
*) exit 2;;
esac
