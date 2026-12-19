FLAGS=-O3 -march=native -std=c++17 -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -shared -fPIC -Wall -Wextra
all: .tmp/curve.so .tmp/dense.so
.tmp/curve.so .tmp/dense.so .tmp/clang.so .tmp/cdense.so: curve.cc
	$(if $(findstring c,$(subst curve,,$@)),clang++,g++) $(FLAGS) $(if $(findstring dense,$@),-DDENSE) $< -o $@

.tmp/hinges.so: hinges.cc
	mkdir -p .tmp
	g++ $(FLAGS) -Wno-maybe-uninitialized $< -o $@
