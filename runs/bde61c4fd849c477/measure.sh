#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")"; pwd)
name=$1
shift
exec /usr/bin/time -a -o "$D/times.txt" -f "$name %U %S %e %M %x" bash "$D/run.sh" "$@"
