PARENT := .cache/parent/runs/cd622103c1d7747d
CXXFLAGS=-std=c++17 -Wall -Wextra -Wno-ignored-attributes -Wno-maybe-uninitialized -Wno-uninitialized -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -shared -I.cache -I$(PARENT)/.cache -I$(PARENT) -I$(PARENT)/.cache/old
all: .cache/crossing.so .cache/place.so .cache/points.so .cache/clock.so
.cache/trace.so: crossing.cc
.cache/%.so: %.cc
	$(CXX) $(CXXFLAGS) $< -o $@ -lmvec
