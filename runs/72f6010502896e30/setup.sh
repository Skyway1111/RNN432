#!/usr/bin/env bash
set -euo pipefail
d="$(realpath "$(dirname "$0")")/.cache/parent"
b="$d/runs/cd622103c1d7747d"
mkdir -p "$d"
git archive bcc1c82de40f828da023d6d13d027e5fd1daa6aa runs/cd622103c1d7747d | tar -x -C "$d"
bash "$b/setup.sh"
sed '/template<class T, int K> int bench/,$d' "$b/.cache/direct.cpp" > "$d/../net.h"
make -s -C "$(dirname "$0")" all
