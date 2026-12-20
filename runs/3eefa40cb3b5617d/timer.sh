#!/usr/bin/env bash
set -eu
d="runs/$RUN"
stamp=$1
shift
exec /usr/bin/time -a -o "$d/cost.txt" -f "$stamp %Uu %Ss %ew %MK %x" "$SCIENCE" -u "$@"
