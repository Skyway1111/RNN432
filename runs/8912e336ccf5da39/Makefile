CXXFLAGS = -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast -std=c++17 -fPIC -shared -Wall

all: .cache/ref.so .cache/libgap.so

.cache/ref.so: reference.cc
	mkdir -p .cache
	$(CXX) $(CXXFLAGS) $< -o $@

.cache/libgap.so: gap.cc
	mkdir -p .cache
	$(CXX) $(CXXFLAGS) $< -o $@
