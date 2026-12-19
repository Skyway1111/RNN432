#include "flow.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __AVX512F__
#include <immintrin.h>
using T = float;
using V = __m512;
inline void set(V &z, int i, float x) { z[i] = x; }
inline V relu(V z) { return _mm512_max_ps(z, V{}); }
inline V negative(V z) { return _mm512_min_ps(z, V{}); }
inline V gate(V anchor, V z) { return anchor > 0 ? z : V{}; }
inline V at(V z, int i) { return _mm512_permutexvar_ps(_mm512_set1_epi32(i), z); }
inline float maximum(V z, unsigned mask) { return _mm512_mask_reduce_max_ps(mask, z); }
inline float minimum(V z, unsigned mask) { return _mm512_mask_reduce_min_ps(mask, z); }
template <int cmp> inline unsigned bits(V z) { return _mm512_cmp_ps_mask(z, V{}, cmp); }
inline V ratio(unsigned mask, V x, V y) { return _mm512_maskz_div_ps(mask, x, y); }
#else
using T = float;
using V = T __attribute__((vector_size(64)));
enum { _CMP_GT_OQ, _CMP_LT_OQ, _CMP_NEQ_OQ, _CMP_EQ_OQ };
inline void set(V &z, int i, float x) { z[i] = x; }
inline V relu(V x) { return x > 0 ? x : V{}; }
inline V negative(V x) { return x < 0 ? x : V{}; }
inline V gate(V a, V x) { return a > 0 ? x : V{}; }
inline V at(V z, int i) { return V{} + z[i]; }
inline float maximum(V z, unsigned m) {
    float f = -INFINITY;
    for (int j = 0; j < 16; j++)
        if (m & (1u << j))
            f = std::max(f, z[j]);
    return f;
}
inline float minimum(V z, unsigned m) { return -maximum(-z, m); }
template <int cmp> inline unsigned bits(V z) {
    unsigned m = 0;
    for (int j = 0; j < 16; j++) {
        bool ok = cmp == _CMP_GT_OQ   ? z[j] > 0
                  : cmp == _CMP_LT_OQ ? z[j] < 0
                  : cmp == _CMP_EQ_OQ ? z[j] == 0
                                      : z[j] != 0;
        m |= unsigned(ok) << j;
    }
    return m;
}
inline V ratio(unsigned m, V a, V b) {
    V r{};
    for (int j = 0; j < 16; j++)
        if (m & (1u << j))
            r[j] = a[j] / b[j];
    return r;
}
#endif

namespace {
using std::max;
using std::min;
constexpr unsigned READ = (1u << 10) - 1;
inline V apply(const V *w, V h, V z) {
    V x{}, y{}, u{};
#pragma GCC unroll 4
    for (int j = 0; j < 16; j += 4) {
        z += h[j] * w[j];
        x += h[j + 1] * w[j + 1];
        y += h[j + 2] * w[j + 2];
        u += h[j + 3] * w[j + 3];
    }
    return (x + z) + (y + u);
}
struct Law {
    Profile r;
    T t[4], half[4];
    explicit Law(Profile profile) : r(profile) {
        for (int i = 0; i < 4; i++) {
            t[i] = std::exp(-T(r.d[i]));
            half[i] = std::exp(-T(.5) * r.d[i]);
        }
    }
    inline T at(T x, T b, int i, int j, bool exact) const {
        if (x >= 1.e10f)
            return 0.f;
        if (exact) {
            T z = b + (1 - b) * x;
            return z > 0.f ? std::exp(-3.f * (r.d[i] + (r.d[j] - r.d[i]) * x / z)) : 0.f;
        }
        b *= half[j] / half[i];
        T z = b + (1 - b) * x;
        T v = max(T(0), t[i] + (t[j] - t[i]) * (x / z));
        return z > 0.f ? v * v * v : 0.f;
    }
};
struct Model {
    V a, r[16], o[16], initial[2];
    explicit Model(const double *w) {
        for (int i = 0; i < 16; i++) {
            set(a, i, w[i]);
            for (int j = 0; j < 16; j++)
                set(r[j], i, w[16 + 16 * i + j]);
            for (int j = 0; j < 16; j++)
                set(o[j], i, i < 10 ? w[272 + 16 * i + j] : 0.);
        }
        initial[0] = apply(r, negative(a), V{});
        initial[1] = apply(r, relu(a), V{});
    }
    inline V start(T v, T w) const { return v * initial[v > 0] + w * a; }
    inline V step(V z, T v) const { return apply(r, relu(z), a * v); }
};
struct Anchor {
    V pre[10], y;
    inline void reset(const Model &w, const Face &f) {
        pre[1] = w.start(f.x[0], f.x[1]);
        for (int t = 2; t < 10; t++)
            pre[t] = w.step(pre[t - 1], f.x[t]);
        y = apply(w.o, relu(pre[9]), V{});
    }
    inline V fixed(const Model &w, const Face &f, int i, int j, T u, T v) const {
        V z;
        if (i == 0)
            z = u * w.initial[f.x[0] > 0] + (j == 1 ? v : f.x[1]) * w.a;
        else
            z = pre[i] + (u - T(f.x[i])) * w.a;
        for (int t = max(1, i) + 1; t < 10; t++)
            z = apply(w.r, gate(pre[t - 1], z), w.a * (t == j ? v : f.x[t]));
        return apply(w.o, gate(pre[9], z), V{});
    }
    inline V move(const Model &w, const Face &f, int i, int j, T u, T v) const {
        V z;
        if (i == 0)
            z = w.start(u, j == 1 ? v : f.x[1]);
        else
            z = pre[i] + (u - T(f.x[i])) * w.a;
        for (int t = max(1, i) + 1; t < 10; t++)
            z = w.step(z, t == j ? v : f.x[t]);
        return apply(w.o, relu(z), V{});
    }
};
inline unsigned ahead(V diff, int q) {
    return (bits<_CMP_GT_OQ>(diff) | ((bits<_CMP_EQ_OQ>(diff)) & ((1u << q) - 1))) & READ;
}
enum Flag { STRAIGHT = 1, EXP = 2, LAST = 4, NEXT = 8, FIXED = 16, SKIP_WATCH = 32, END = 128, STREAM = 256 };
// Clip the nine rival half-lines. Continue a losing chord beyond its endpoint
// only in the extrapolated-tail control.
inline T chord(V left, V right, unsigned a, unsigned b, const Law &law, int s, int k, T bend, bool extend,
               bool exact, T &extra) {
    if ((a & b) && !extend)
        return 0.f;
    if (!(a | b))
        return law.r.sf[s] - law.r.sf[k];
    V denom = left - right;
    unsigned nonzero = bits<_CMP_NEQ_OQ>(denom);
    if (extend) {
        if (a & ~bits<_CMP_GT_OQ>(denom))
            return 0.f;
        b = bits<_CMP_LT_OQ>(denom) & READ;
    }
    V root = ratio((a | b) & nonzero, left, denom);
    T x = a ? maximum(root, a) : 0.f;
    T y = b ? minimum(root, b) : (extend ? INFINITY : 1.f);
    if (x >= y)
        return 0.f;
    T high = a ? law.at(x, bend, s, k, exact) : law.r.sf[s];
    T low = b ? law.at(y, bend, s, k, exact) : (extend ? 0.f : law.r.sf[k]);
    T mass = high - low;
    if (x >= 1.f) {
        extra = mass;
        return 0.f;
    }
    return mass;
}
constexpr int SETUP = 2048, GEOM = 850, TIE = 48 + 8 * 288 + 16 + 256 + 142;
constexpr int SHIFT = 48 + 256 + 160;
inline int steps(int i) { return 9 - max(1, i); }
inline int charge(int i) { return SHIFT + 288 * steps(i); }
template <int preset = 0>
static double stream(const double *wgt, const Face *f, const Profile *profile, int n, int cap, int mode,
                     int *c, float *result) {
    if constexpr (preset)
        mode = preset;
    Model w(wgt);
    Law laws[2] = {Law(profile[0]), Law(profile[1])};
    int cost = SETUP + GEOM * n;
    double total[2] = {};
    int side[2] = {};
    Anchor base;
    for (int h = 0; h < n; h++) {
        const Face &g = f[h];
        int s = g.up;
        int x = g.a, y = g.b, z = g.c;
        int i0 = min(x, s ? y : z), i1 = min(y, s ? x : z);
        int reserve = TIE + 3 * (charge(i0) + charge(i1));
        if (cost + reserve > cap)
            break;
        cost += TIE;
        ++side[s];
        const Law &r = laws[s];
        base.reset(w, g);
        T spread = maximum(base.y, READ) - minimum(base.y, READ);
        for (int b = 0; b < 2; b++) {
            int q = b ? y : x, p = s ? (b ? x : y) : z;
            int i = min(p, q), j = max(p, q);
            V d = base.y - at(base.y, q);
            unsigned m = ahead(d, q);
            int k = 1;
            T val = 0.f;
            if (!m) {
                ++c[1];
                T lead = -maximum(d, READ ^ (1u << q));
                T test = r.r.watch * ((!s && p < q) ? .5f : 1.f);
                if ((mode & (STRAIGHT | SKIP_WATCH)) ||
                    (lead > test * spread && (!(mode & LAST) || p != 9))) {
                    total[s] += 1.;
                    if (result)
                        result[2 * h + b] = 1.f;
                    continue;
                }
                ++c[2];
                k = 2;
            }
            int old = 0;
            for (; k <= 3; k++) {
                cost += charge(i);
                c[4 + k]++;
                c[8] += steps(i);
                T xp = g.xp[k - 1], xq = g.xq[k - 1];
                T v1 = i == p ? xp : xq, v2 = i == p ? xq : xp;
                V yk = (mode & FIXED) ? base.fixed(w, g, i, j, v1, v2) : base.move(w, g, i, j, v1, v2);
                V d1 = yk - at(yk, q);
                unsigned m1 = ahead(d1, q);
                T bend = (old == k - 1 && !(mode & STRAIGHT)) ? g.bend[k - 1] : 1.f;
                T extra = 0.f;
                bool ext = m1 && k == 3 && (mode & END);
                val += chord(d, d1, m, m1, r, old, k, bend, ext, mode & EXP, extra);
                val += extra;
                if (!m1) {
                    if (k == 1 && (mode & NEXT) &&
                        -maximum(d1, READ ^ (1u << q)) <= .01f * (maximum(d1, READ) - minimum(d1, READ))) {
                        ++c[9];
                    } else {
                        val += r.r.sf[k];
                        break;
                    }
                }
                old = k;
                d = d1;
                m = m1;
            }
            total[s] += val;
            if (result)
                result[2 * h + b] = val;
        }
    }
    c[0] = cost;
    c[3] = side[0];
    c[4] = side[1];
    if (result)
        std::fill(result + 2 * (side[0] + side[1]), result + 2 * n, -1.f);
    return (2. * total[0] / side[0] + total[1] / side[1]) / 6.;
}
} // namespace
extern "C" void solve(const double *w, int batch, const Face *f, const Profile *r, int n, int cap, int mode,
                      int *c, double *out, float *rays) {
    if (mode == (STREAM | LAST | NEXT)) {
        for (int j = 0; j < batch; j++)
            out[j] = stream<STREAM | LAST | NEXT>(w + 432 * j, f, r, n, cap, mode, c + j * 10,
                                                  rays ? rays + j * 2 * n : nullptr);
        return;
    }
    for (int j = 0; j < batch; j++)
        out[j] = stream(w + 432 * j, f, r, n, cap, mode, c + j * 10, rays ? rays + j * 2 * n : nullptr);
}
