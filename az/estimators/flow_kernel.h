#pragma once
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
constexpr int SETUP = 2048, GEOM = 850, TIE = 48 + 8 * 288 + 16 + 256 + 142;
constexpr int SHIFT = 48 + 256 + 160;
inline unsigned ahead(V diff, int q) {
    return (bits<_CMP_GT_OQ>(diff) | ((bits<_CMP_EQ_OQ>(diff)) & ((1u << q) - 1))) & READ;
}
// XOR indexing pairs each output with its input using two fixed shuffles.
template <int k> inline V lane(V h) {
#ifdef __AVX512F__
    constexpr int x = k / 4, y = k % 4;
    if constexpr (x)
        h = _mm512_shuffle_f32x4(h, h, 228 ^ (x * 85));
    if constexpr (y)
        h = _mm512_permute_ps(h, 228 ^ (y * 85));
    return h;
#else
    V z{};
    for (int j = 0; j < 16; j++)
        z[j] = h[j ^ k];
    return z;
#endif
}

template <int j> inline void stripe(const V *w, V h, V &a, V &b, V &c, V &d) {

    a += lane<j>(h) * w[j];
    b += lane<j + 1>(h) * w[j + 1];
    c += lane<j + 2>(h) * w[j + 2];
    d += lane<j + 3>(h) * w[j + 3];
}
inline V shuffled(const V *w, V h, V a) {
    V b{}, c{}, d{};
    stripe<0>(w, h, a, b, c, d);
    stripe<4>(w, h, a, b, c, d);
    stripe<8>(w, h, a, b, c, d);
    stripe<12>(w, h, a, b, c, d);
    return (a + b) + (c + d);
}
template <bool striped> struct Layers {
    static inline V apply(const V *w, V h, V z) {
        if constexpr (striped)
            return shuffled(w, h, z);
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

    V a, r[16], o[16], initial[2];
    explicit Layers(const double *w) {
        for (int i = 0; i < 16; i++) {
            set(a, i, w[i]);
            for (int j = 0; j < 16; j++)
                set(r[j], i, w[16 + 16 * i + (striped ? i ^ j : j)]);
            for (int j = 0; j < 16; j++)
                set(o[j], i, i < 10 ? w[272 + 16 * i + (striped ? i ^ j : j)] : 0.);
        }
        initial[0] = apply(r, negative(a), V{});
        initial[1] = apply(r, relu(a), V{});
    }
    inline V start(T v, T w) const { return v * initial[v > 0] + w * a; }
    inline V step(V z, T v) const { return apply(r, relu(z), a * v); }
};
template <bool striped> struct Snapshot {
    using Model = Layers<striped>;
    V pre[10], y;
    inline void reset(const Model &w, const Face &f) {
        pre[1] = w.start(f.x[0], f.x[1]);
        for (int t = 2; t < 10; t++)
            pre[t] = w.step(pre[t - 1], f.x[t]);
        y = w.apply(w.o, relu(pre[9]), V{});
    }
    inline V fixed(const Model &w, const Face &f, int i, int j, T u, T v) const {
        V z;
        if (i == 0)
            z = u * w.initial[f.x[0] > 0] + (j == 1 ? v : f.x[1]) * w.a;
        else
            z = pre[i] + (u - T(f.x[i])) * w.a;
        for (int t = max(1, i) + 1; t < 10; t++)
            z = w.apply(w.r, gate(pre[t - 1], z), w.a * (t == j ? v : f.x[t]));
        return w.apply(w.o, gate(pre[9], z), V{});
    }
    inline V move(const Model &w, const Face &f, int i, int j, T u, T v) const {
        V z;
        if (i == 0)
            z = w.start(u, j == 1 ? v : f.x[1]);
        else
            z = pre[i] + (u - T(f.x[i])) * w.a;
        for (int t = max(1, i) + 1; t < 10; t++)
            z = w.step(z, t == j ? v : f.x[t]);
        return w.apply(w.o, relu(z), V{});
    }
};
} // namespace
