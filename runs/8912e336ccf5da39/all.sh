#!/usr/bin/env bash
# Primary reproduction and secondary checks, written to RUN_OUT.
source "$(dirname "$0")/run.sh"
"$SCIENCE" "$R/diagnostics.py"
"$SCIENCE" "$R/recount.py"
make -s -C "$R" -f Makefile -f - .cache/fair.so <<'MAKE'
.cache/fair.so: fair.cc gap.cc
	$(CXX) $(CXXFLAGS) $< -o $@
MAKE
"$SCIENCE" "$R/fair.py"
"$SCIENCE" "$R/boundary.py" forecast
sha256sum "$RUN_OUT/limits.npz"
"$SCIENCE" "$R/boundary.py" reference 0 &
pid=$!
"$SCIENCE" "$R/boundary.py" reference 1
wait "$pid"
"$SCIENCE" "$R/boundary.py" score
"$SCIENCE" "$R/probe.py" lock
sha256sum "$RUN_OUT/rays.npz"
"$SCIENCE" "$R/probe.py" observe 0 &
pid=$!
"$SCIENCE" "$R/probe.py" observe 1
wait "$pid"
"$SCIENCE" "$R/probe.py" score
"$SCIENCE" "$R/misses.py"
