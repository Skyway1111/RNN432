#pragma once
#include <immintrin.h>

// One SIMD vector of 16 units (or two register halves for the float64 control).
#ifdef WIDE
using T = double;
struct V {
    __m512d lo, hi;
    double operator[](int i) const { return i < 8 ? lo[i] : hi[i - 8]; }
};
inline void set(V &z, int i, double x) {
    if (i < 8)
        z.lo[i] = x;
    else
        z.hi[i - 8] = x;
}
inline V operator+(V x, V y) {
    return {x.lo + y.lo, x.hi + y.hi};
}
inline V operator-(V x, V y) {
    return {x.lo - y.lo, x.hi - y.hi};
}
inline V operator*(double a, V x) {
    return {a * x.lo, a * x.hi};
}
inline V operator*(V x, double a) {
    return a * x;
}
inline V &operator+=(V &x, V y) {
    return x = x + y;
}
inline V at(V z, int i) {
    __m512d v = _mm512_set1_pd(z[i]);
    return {v, v};
}
inline V relu(V z) {
    return {_mm512_max_pd(z.lo, __m512d{}), _mm512_max_pd(z.hi, __m512d{})};
}
inline V negative(V z) {
    return {_mm512_min_pd(z.lo, __m512d{}), _mm512_min_pd(z.hi, __m512d{})};
}
inline V gate(V anchor, V z) {
    return {anchor.lo > 0 ? z.lo : __m512d{}, anchor.hi > 0 ? z.hi : __m512d{}};
}
inline double maximum(V z, unsigned mask) {
    return std::max(_mm512_mask_reduce_max_pd(mask, z.lo), _mm512_mask_reduce_max_pd(mask >> 8, z.hi));
}
inline double minimum(V z, unsigned mask) {
    return std::min(_mm512_mask_reduce_min_pd(mask, z.lo), _mm512_mask_reduce_min_pd(mask >> 8, z.hi));
}
template <int cmp> inline unsigned bits(V z) {
    return unsigned(_mm512_cmp_pd_mask(z.lo, __m512d{}, cmp)) |
           (unsigned(_mm512_cmp_pd_mask(z.hi, __m512d{}, cmp)) << 8);
}
inline V ratio(unsigned mask, V x, V y) {
    return {_mm512_maskz_div_pd(mask, x.lo, y.lo), _mm512_maskz_div_pd(mask >> 8, x.hi, y.hi)};
}
#else
using T = float;
using V = __m512;
inline void set(V &z, int i, float x) {
    z[i] = x;
}
inline V relu(V z) {
    return _mm512_max_ps(z, V{});
}
inline V negative(V z) {
    return _mm512_min_ps(z, V{});
}
inline V gate(V anchor, V z) {
    return anchor > 0 ? z : V{};
}
inline V at(V z, int i) {
    return _mm512_permutexvar_ps(_mm512_set1_epi32(i), z);
}
inline float maximum(V z, unsigned mask) {
    return _mm512_mask_reduce_max_ps(mask, z);
}
inline float minimum(V z, unsigned mask) {
    return _mm512_mask_reduce_min_ps(mask, z);
}
template <int cmp> inline unsigned bits(V z) {
    return _mm512_cmp_ps_mask(z, V{}, cmp);
}
inline V ratio(unsigned mask, V x, V y) {
    return _mm512_maskz_div_ps(mask, x, y);
}
#endif
