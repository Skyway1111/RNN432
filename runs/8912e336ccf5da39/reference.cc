// A batch of eight independent sequences per column. No estimator code.
#include <algorithm>
#include <cstdint>
using V = double __attribute__((vector_size(64)));
static inline V load(const double *p) {
    V a;
    __builtin_memcpy(&a, p, 64);
    return a;
}
extern "C" int classify(const double *x, int n, const double *a, const double *r, const double *o,
                        int *pred) {
    int hits = 0;
    for (int k = 0; k < n; k += 8) {
        V h[2][16];
        V y = load(x + k);
        for (int i = 0; i < 16; i++) {
            V z = y * a[i];
            h[0][i] = z > 0 ? z : V{};
        }
        for (int t = 1; t < 10; t++) {
            const V *prev = h[(t - 1) & 1];
            y = load(x + k + t * n);
            for (int i = 0; i < 16; i++) {
                V z = y * a[i];
#pragma GCC unroll 16
                for (int j = 0; j < 16; j++)
                    z += prev[j] * r[i * 16 + j];
                h[t & 1][i] = z > 0 ? z : V{};
            }
        }
        V mx = load(x + k), maxid{}, sec{}, secid{}, best{}, winner{};
        for (int i = 0; i < 10; i++) {
            V val{};
#pragma GCC unroll 16
            for (int j = 0; j < 16; j++)
                val += h[1][j] * o[i * 16 + j];
            if (i == 0) {
                best = val;
                continue;
            }
            y = load(x + k + i * n);
            if (i == 1) {
                sec = y;
                secid += 1.;
            }
            auto up = y > mx, mid = y > sec, first = val > best;
            secid = up ? maxid : (mid ? (V{} + double(i)) : secid);
            sec = up ? mx : (mid ? y : sec);
            mx = up ? y : mx;
            maxid = up ? (V{} + double(i)) : maxid;
            best = first ? val : best;
            winner = first ? (V{} + double(i)) : winner;
        }
        for (int j = 0; j < 8; j++) {
            hits += winner[j] == secid[j];
            if (pred) pred[k + j] = int(winner[j]);
        }
    }
    return hits;
}
