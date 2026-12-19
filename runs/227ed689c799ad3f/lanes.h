#pragma once
#include <immintrin.h>
#include <cstring>

#ifdef WIDE
using T = double;
using V = double __attribute__((vector_size(128)));
template <int cmp> inline unsigned bits(const V &x) {
    __m512d y[2];
    std::memcpy(y, &x, sizeof(x));
    return _mm512_cmp_pd_mask(y[0], __m512d{}, cmp) |
           (unsigned(_mm512_cmp_pd_mask(y[1], __m512d{}, cmp)) << 8);
}
inline V at(const V &x, int h) {
    return V{} + x[h];
}
#else
using T = float;
using V = __m512;
template <int cmp> inline unsigned bits(V x) {
    return _mm512_cmp_ps_mask(x, V{}, cmp);
}
inline V at(V x, int h) {
    return _mm512_permutexvar_ps(_mm512_set1_epi32(h), x);
}
#endif
inline void set(V &x, int i, T v) {
    x[i] = v;
}
