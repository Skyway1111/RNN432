#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$0")
archive="$R/.cache/old"
sha=97e73445619d98f94cfd9ddcd96807386e2cdd2e
mkdir -p "$archive"
for file in gap.py gap.cc fair.cc reference.cc Makefile; do
    git show "$sha:runs/8912e336ccf5da39/$file" > "$archive/$file"
done
make -s -C "$archive" -f Makefile -f - all .cache/fair.so <<'MAKE'
.cache/fair.so: fair.cc gap.cc
	$(CXX) $(CXXFLAGS) $< -o $@
MAKE
make -s -C "$R"
