// Independent Gaussian sampler. AVX512 across inputs, one model per call.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

using D = __m512d;
using F = __m512;
using U = __m512i;
extern "C" D _ZGVeN8v_log(D), _ZGVeN8v_cos(D), _ZGVeN8v_sin(D);
extern "C" F _ZGVeN16v_logf(F), _ZGVeN16v_cosf(F), _ZGVeN16v_sinf(F);

// SplitMix64 + xoshiro256++ 1.0 (Blackman & Vigna, https://prng.di.unimi.it/).
struct Random {
    U s[4];
    explicit Random(uint64_t seed) {
        for (auto &x : s) {
            uint64_t temp[8];
            for (auto &v : temp) {
                uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                v = z ^ (z >> 31);
            }
            x = _mm512_loadu_si512(temp);
        }
    }
    inline U next() {
        U out = _mm512_add_epi64(_mm512_rol_epi64(_mm512_add_epi64(s[0], s[3]), 23), s[0]);
        U t = _mm512_slli_epi64(s[1], 17);
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = _mm512_rol_epi64(s[3], 45);
        return out;
    }
    inline void normals(D &a, D &b) {
        D x = _mm512_cvtepi64_pd(_mm512_srli_epi64(next(), 12)) + 0.5;
        D y = _mm512_cvtepi64_pd(_mm512_srli_epi64(next(), 12)) + 0.5;
        D r = _mm512_sqrt_pd(-2.0 * _ZGVeN8v_log(x * 0x1p-52));
        D t = (y * 0x1p-52 - 0.5) * (2. * M_PI);
        a = r * _ZGVeN8v_cos(t);
        b = r * _ZGVeN8v_sin(t);
    }
    inline void normals(F &a, F &b) {
        F x = _mm512_cvtepi32_ps(_mm512_srli_epi32(next(), 9)) + 0.5f;
        F y = _mm512_cvtepi32_ps(_mm512_srli_epi32(next(), 9)) + 0.5f;
        F r = _mm512_sqrt_ps(-2.f * _ZGVeN16v_logf(x * 0x1p-23f));
        F t = (y * 0x1p-23f - 0.5f) * float(2. * M_PI);
        a = r * _ZGVeN16v_cosf(t);
        b = r * _ZGVeN16v_sinf(t);
    }
};
template <class T> struct Net {
    typedef T V __attribute__((vector_size(64)));
    T a[16], r[256], o[160], pos[16], neg[16];
    explicit Net(const double *w) {
        for (int i = 0; i < 16; i++)
            a[i] = w[i];
        for (int i = 0; i < 256; i++)
            r[i] = w[16 + i];
        for (int i = 0; i < 160; i++)
            o[i] = w[272 + i];
        for (int i = 0; i < 16; i++) {
            T p = 0, m = 0;
            for (int j = 0; j < 16; j++)
                (a[j] > 0 ? p : m) += r[16 * i + j] * a[j];
            pos[i] = p;
            neg[i] = m;
        }
    }
    template <int out, bool hidden>
    inline __attribute__((always_inline)) void layer(const V *h, V *result, V x) const {
        const T *w = hidden ? r : o;
        V z[out];
#pragma GCC unroll 16
        for (int i = 0; i < out; ++i)
            z[i] = hidden ? x * a[i] : V{};
#pragma GCC unroll 16
        for (int j = 0; j < 16; ++j) {
#pragma GCC unroll 16
            for (int i = 0; i < out; i++)
                z[i] += h[j] * w[i * 16 + j];
        }
#pragma GCC unroll 16
        for (int i = 0; i < out; ++i)
            result[i] = hidden ? (z[i] > 0 ? z[i] : V{}) : z[i];
    }
    template <bool trace> inline int evaluate(const V *x, int *detail) const {
        V h[2][16], logits[10];
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) {
            V z = x[1] * a[i] + x[0] * (x[0] > 0 ? V{} + pos[i] : V{} + neg[i]);
            h[0][i] = z > 0 ? z : V{};
        }
#pragma GCC unroll 1
        for (int t = 2; t < 10; ++t)
            layer<16, true>(h[t & 1], h[(t + 1) & 1], x[t]);
        layer<10, false>(h[0], logits, V{});
        V top = x[0], sec = x[1], p{}, q = V{} + T(1), win{}, best = logits[0];
#pragma GCC unroll 9
        for (int i = 1; i < 10; i++) {
            V id = V{} + T(i), v = x[i];
            q = v > top ? p : (v > sec ? id : q);
            sec = v > top ? top : (v > sec ? v : sec);
            p = v > top ? id : p;
            top = v > top ? v : top;
            win = logits[i] > best ? id : win;
            best = logits[i] > best ? logits[i] : best;
        }
        if (trace) {
            for (int j = 0; j < width; ++j) {
                detail[2 * j] = int(win[j]);
                detail[2 * j + 1] = int(q[j]);
            }
        }
        if constexpr (std::is_same_v<T, double>)
            return __builtin_popcount(_mm512_cmp_pd_mask(q, win, _CMP_EQ_OQ));
        else
            return __builtin_popcount(_mm512_cmp_ps_mask(q, win, _CMP_EQ_OQ));
    }
    static constexpr int width = 64 / sizeof(T);
    template <bool generate, bool trace> int run(T *input, int n, Random &rng, int *detail) const {
        int hits = 0;
        for (int k = 0; k < n; k += width) {
            V x[10];
            if constexpr (generate)
                for (int i = 0; i < 10; i += 2)
                    rng.normals(x[i], x[i + 1]);
            for (int i = 0; i < 10; ++i) {
                if constexpr (!generate)
                    memcpy(&x[i], input + k + i * n, 64);
                else if constexpr (trace)
                    memcpy(input + k + i * n, &x[i], 64);
            }
            hits += evaluate<trace>(x, trace ? detail + 2 * k : nullptr);
        }
        return hits;
    }
};
template <class T>
static void sample(const double *w, int length, int n, T *x, uint64_t seed, bool generate, int *trace,
                   int *counts) {
    Random rng(seed);
    if (n % Net<T>::width)
        __builtin_trap();
    for (int b = 0; b < length; b++) {
        Net<T> net(w + b * 432);
        if (trace) {
            counts[b] = generate ? net.template run<true, true>(x, n, rng, trace)
                                 : net.template run<false, true>(x, n, rng, trace);
        } else {
            counts[b] = generate ? net.template run<true, false>(x, n, rng, nullptr)
                                 : net.template run<false, false>(x, n, rng, nullptr);
        }
        if (!generate || trace)
            x += 10 * n;
        if (trace)
            trace += 2 * n;
    }
}
extern "C" void iid(const double *w, int length, int n, void *x, uint64_t seed, int bits, int generate,
                    int *trace, int *counts) {
    if (bits == 64)
        sample(w, length, n, (double *)x, seed, generate, trace, counts);
    else
        sample(w, length, n, (float *)x, seed, generate, trace, counts);
}
