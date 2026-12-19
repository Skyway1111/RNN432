# Faster of the two compilers on each kernel in randomized development timings.
FLAGS = -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -std=c++17 -fPIC -shared -Wall -Wextra
all: .cache/timer.so .cache/iid.so .cache/libflow.so .cache/wide.so .cache/place.so .cache/policies.so .cache/endpoints.so

.cache/iid.so: iid.cc
	mkdir -p .cache
	clang++ $(FLAGS) -Wno-unknown-pragmas $< -o $@ -lmvec

.cache/place.so: place.cc faces.h
	mkdir -p .cache
	$(CXX) $(FLAGS) $< -o $@

.cache/wide.so .cache/libflow.so: flow.cc faces.h packed.h
	mkdir -p .cache
	$(CXX) $(FLAGS) $(if $(findstring wide,$@),-DWIDE) $< -o $@

.cache/timer.so: timer.cc
	mkdir -p .cache
	$(CXX) $(FLAGS) $< -o $@

.cache/policies.so: policies.cc flow.cc faces.h packed.h
	mkdir -p .cache
	$(CXX) $(FLAGS) $< -o $@

.cache/endpoints.so: endpoints.cc flow.cc faces.h packed.h
	mkdir -p .cache
	$(CXX) $(FLAGS) $< -o $@
