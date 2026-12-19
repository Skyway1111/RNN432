#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")/.cache
mkdir -p "$d"
pull() {
    local commit=$1 dir=$2 name
    shift 2
    for name; do
        git show "$commit:$dir/$name" > "$d/$name"
    done
}
pull a6194a12e2da979b02f6ba29a9e23af69183ba67 runs/84b05bf86be40271 refine.py sweep.cpp sweep.py
pull 97e73445619d98f94cfd9ddcd96807386e2cdd2e runs/8912e336ccf5da39 gap.py gap.cc Makefile
git show 97e73445619d98f94cfd9ddcd96807386e2cdd2e:runs/8912e336ccf5da39/audit.py > "$d/parent_audit.py"
pull 0f5d13c88661cee52a7a05d2a0541441d145ace8 runs/a0f121497e34cbd7 ordinary.npz active.npz late0.npz
sha256sum "$d"/{Makefile,active.npz,gap.cc,gap.py,late0.npz,ordinary.npz,refine.py,sweep.cpp,sweep.py}
