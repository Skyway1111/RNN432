FLAGS = -O3 -std=c++17 -fPIC -shared -march=native -mprefer-vector-width=512 -fno-math-errno -ffp-contract=fast -Wall -Wextra
all: tmp/sheet.so tmp/wide.so tmp/direct.so
tmp/sheet.so tmp/wide.so tmp/direct.so: sheet.cc lanes.h
	mkdir -p tmp
	g++ $(FLAGS) $(if $(findstring wide,$@),-DWIDE -DDIRECT) $(if $(findstring direct,$@),-DDIRECT) $< -o $@
tmp/audit.so: audit.cc sheet.cc lanes.h
	mkdir -p tmp
	g++ $(FLAGS) $< -o $@
tmp/points.so: points.cc sheet.cc lanes.h
	mkdir -p tmp
	g++ $(FLAGS) $< -o $@
tmp/couple.so: couple.cc tmp/gap/iid.cc
	clang++ $(FLAGS) -Wno-unknown-pragmas $< -o $@ -lmvec
