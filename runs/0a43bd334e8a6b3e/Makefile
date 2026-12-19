FLAGS=-O3 -march=native -std=c++17 -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -shared -fPIC -Wall -Wextra
.PHONY: all pilots
all: .tmp/hinges.so .tmp/stagger.so .tmp/clocks.so .tmp/edit.so .tmp/dose.so .tmp/release.so .tmp/switch.so .tmp/bank.so
pilots: .tmp/curve.so .tmp/dense.so .tmp/clang.so .tmp/cdense.so .tmp/sec.so
.tmp/curve.so .tmp/dense.so .tmp/clang.so .tmp/cdense.so: curve.cc
	mkdir -p .tmp
	$(if $(findstring c,$(subst curve,,$@)),clang++,g++) $(FLAGS) $(if $(findstring dense,$@),-DDENSE) $< -o $@

.tmp/hinges.so: hinges.cc
	mkdir -p .tmp
	g++ $(FLAGS) -Wno-maybe-uninitialized $< -o $@

.tmp/stagger.so: points.cc .tmp/tri/sheet.cc
	g++ $(FLAGS) $< -o $@

.tmp/clocks.so: clocks.cc
	g++ $(FLAGS) $< -o $@

.tmp/edit.so: edit.cc .tmp/tri/sheet.cc
	g++ $(FLAGS) $< -o $@

.tmp/sec.so: curve.cc pilots/secant.patch
	mkdir -p .tmp
	patch -s -o .tmp/sec.cc curve.cc < pilots/secant.patch
	g++ $(FLAGS) -DDENSE .tmp/sec.cc -o $@

.tmp/dose.so: dose.cc edit.cc .tmp/tri/sheet.cc
	g++ $(FLAGS) -Wno-maybe-uninitialized $< -o $@

.tmp/release.so: hinges.cc release.patch
	mkdir -p .tmp
	patch -s -o .tmp/release.cc hinges.cc < release.patch
	g++ $(FLAGS) -Wno-maybe-uninitialized -Wno-unused-parameter .tmp/release.cc -o $@

.tmp/switch.so .tmp/bank.so: .tmp/%.so: %.cc .tmp/direct.cpp
	g++ $(FLAGS) -Wno-maybe-uninitialized -Wno-ignored-attributes $< -lmvec -o $@
