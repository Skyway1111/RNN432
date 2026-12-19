all: .cache/direct.so .cache/affine.so .cache/long.so .cache/grid.so .cache/scalar.so .cache/detail.so .cache/points.so .cache/timer.so .cache/repeat.so
CXXFLAGS=-O3 -std=c++17 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -fPIC -shared -Wno-ignored-attributes -I.cache/old
.cache/direct.so: .cache/direct.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lmvec
.cache/affine.so .cache/long.so: affine.cc line.h spin.h
	$(CXX) $(CXXFLAGS) $(if $(findstring long,$@),-DWIDE) $< -o $@
.cache/grid.so .cache/scalar.so: grid.cc line.h vect.h
	$(CXX) $(CXXFLAGS) $(if $(findstring scalar,$@),-DSCALAR) $< -o $@ -lmvec
.cache/detail.so: detail.cc
	$(CXX) $(CXXFLAGS) $< -o $@
.cache/points.so: points.cc .cache/direct.cpp
	$(CXX) $(CXXFLAGS) -I.cache $< -o $@ -lmvec
.cache/timer.so: timer.cc line.h
	$(CXX) $(CXXFLAGS) $< -o $@
.cache/repeat.so: .cache/repeat.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
