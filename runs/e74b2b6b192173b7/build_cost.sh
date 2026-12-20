#!/usr/bin/env bash
set -euo pipefail
d="$(dirname "$0")"
f="$d/.cache"
sed '/^static double joint/,$d' "$d/race.cpp" > "$f/direct_only.cpp"
cat >> "$f/direct_only.cpp" <<'CPP'
extern "C" double direct(int mode,int tile,const double *w,float *x,int n,uint64_t *s) {
    alignas(64) float f[432];
    for(int i=0;i<432;i++)f[i]=w[i];
    return tile==4?baseline<4>(mode,f,x,n,s):baseline<8>(mode,f,x,n,s);
}
CPP
for j in 1 2 3; do
    /usr/bin/time -f 'fresh and bank library build user sys wall peakKiB %U %S %e %M' \
        g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -ffp-contract=fast \
            -fno-math-errno -fPIC -shared -Wno-ignored-attributes "$f/direct_only.cpp" -lmvec -o "$f/direct_only.so"
done
