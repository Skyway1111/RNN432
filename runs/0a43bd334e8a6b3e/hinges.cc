// One-dimensional margins of all ten scores as a leading input arrives.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {
using V = __m512;
using std::max;
using std::min;
constexpr int NMAX = 192;
constexpr int SETUP = 13312, GEOM = 720, FIELDS = 10;
struct Cell {
    double x[10], i, j, k, unused[3], z, high, w[3], den;
};
struct Net {
    V a, R[16], O[16], first[2]{}, RR[16]{}, OR[16]{}, DR[16], DO[16], AR[16], AO[16], sR{}, sO{};
    V P[2][17]{}, Q[2][17]{};
    unsigned low[2]{};
    // For fixed sign of the first input the second step crosses at most 16 gates.
    void prepare(int sign) {
        int order[16], count = 0;
        double level[16];
        V old = first[sign] * (sign ? 1.f : -1.f);
        for (int g = 0; g < 16; g++) {
            if (a[g] < 0 || (a[g] == 0 && old[g] > 0)) {
                low[sign] |= 1u << g;
                P[sign][0] += first[sign][g] * R[g];
                Q[sign][0] += a[g] * R[g];
            }
            if (a[g] == 0)
                continue;
            double root = -double(old[g]) / a[g];
            int h = count++;
            while (h && level[h - 1] > root) {
                level[h] = level[h - 1];
                order[h] = order[h - 1];
                --h;
            }
            level[h] = root;
            order[h] = g;
        }
        for (int h = 0; h < count; h++) {
            int g = order[h];
            P[sign][h + 1] = P[sign][h] + (a[g] > 0 ? first[sign][g] : -first[sign][g]) * R[g];
            Q[sign][h + 1] = Q[sign][h] + AR[g];
        }
    }
    inline V start(float x, float y, float z) const {
        int sign = x > 0;
        V v = first[sign] * x + a * y;
        unsigned mask = _mm512_cmp_ps_mask(v, V{}, _CMP_GT_OQ);
        int bin = __builtin_popcount(mask ^ low[sign]);
        return P[sign][bin] * x + Q[sign][bin] * y + a * z;
    }
    Net(const double *p) {
        for (int i = 0; i < 16; i++) {
            a[i] = p[i];
            for (int j = 0; j < 16; j++) {
                R[j][i] = p[16 + i * 16 + j];
                O[j][i] = i < 10 ? p[272 + i * 16 + j] : 0;
            }
        }
        for (int j = 0; j < 16; j++) {
            AR[j] = std::abs(a[j]) * R[j];
            AO[j] = std::abs(a[j]) * O[j];
            first[a[j] > 0] += a[j] * R[j];
            sR += a[j] * R[j];
            sO += a[j] * O[j];
        }
        for (int j = 0; j < 16; j++) {
            for (int l = 0; l < 16; l++) {
                DR[j][l] = R[(j + l) % 16][l];
                DO[j][l] = O[(j + l) % 16][l];
                RR[j] += R[l] * R[j][l];
                OR[j] += O[l] * R[j][l];
            }
        }
        prepare(0);
        prepare(1);
    }
};
struct Overflow {};
static_assert(sizeof(Cell) == 22 * sizeof(double));
struct Work {
    int used = 0, extra = 0, roots = 0, pieces = 0, active = 0, saved = 0;
    // Pay all columns evaluated by SIMD, including inactive ones.
    inline int spent() const { return used + extra; }
    inline void reserve(int cost, int limit) const {
        if (spent() + cost > limit)
            throw Overflow{};
    }
    template <int N, int K = 1> inline void charge(unsigned mask) {
        int n = __builtin_popcount(mask);
        active += n;
        used += 16 + K * N * n;
        extra += K * N * (16 - n);
    }
};
struct KnotList {
    V g[NMAX];
    int basis[NMAX];
    float gain[NMAX];
    float x[NMAX + 1];
    int n;
};
inline int pop(unsigned &mask) {
    int j = __builtin_ctz(mask);
    mask &= mask - 1;
    return j;
}
inline unsigned positive(V x) {
    return _mm512_cmp_ps_mask(x, V{}, _CMP_GT_OQ);
}
inline V lane(V x, int j) {
    return _mm512_permutexvar_ps(_mm512_set1_epi32(j), x);
}
template <int shift> inline V rot(V x) {
    auto v = _mm512_castps_si512(x);
    return _mm512_castsi512_ps(_mm512_alignr_epi32(v, v, shift));
}
// Diagonal layout. Each output lane reads its own cyclic order of inputs.
inline V project(const V *m, V z, unsigned mask) {
    V h = _mm512_maskz_mov_ps(mask, z);
    V a{}, b{}, c{}, d{};
#define UPDATE(j)                                                                                       \
    a += m[j] * rot<j>(h);                                                                              \
    b += m[j + 1] * rot<j + 1>(h);                                                                      \
    c += m[j + 2] * rot<j + 2>(h);                                                                      \
    d += m[j + 3] * rot<j + 3>(h);
    UPDATE(0)
        UPDATE(4) UPDATE(8) UPDATE(12)
#undef UPDATE
            return (a + b) +
        (c + d);
}
struct Gauss {
    double t[161][6];
    Gauss() {
        for (int i = 0; i <= 160; i++) {
            double z = (i - 80) / 16., v = .39894228040143268 * std::exp(-.5 * z * z);
            auto &q = t[i];
            q[0] = .5 * std::erfc(-.70710678118654752 * z);
            q[1] = v;
            for (int j = 1; j <= 4; j++)
                q[j + 1] = (-z * q[j] - (j - 1) * q[j - 1] / j) / (j + 1);
        }
    }
} const law;
inline double cdf(float x) {
    if (std::abs(x) > 5)
        return .5 * std::erfc(-.70710678118654752 * double(x));
    int j = _mm_cvtss_si32(_mm_set_ss(x * 16));
    const auto &a = law.t[80 + j];
    double d = x - j / 16.;
    return a[0] + d * (a[1] + d * (a[2] + d * (a[3] + d * (a[4] + d * a[5]))));
}
struct Window {
    float lo = 0, hi = 0;
    double total = 0;
    inline void finish(Work &cost) {
        if (lo < hi) {
            total += cdf(hi) - cdf(lo);
            cost.used += 21;
        }
    }
    inline void add(float a, float b, Work &cost) {
        if (a >= b)
            return;
        if (a != hi) {
            finish(cost);
            lo = a;
        }
        hi = b;
    }
};
struct Packed {
    float x[10][16];
    int first;
    int count;
};
static_assert(sizeof(Packed) == 162 * sizeof(float));
inline void transpose(V *out, const V *in) {
    V a[16], b[16];
#pragma GCC unroll 8
    for (int i = 0; i < 16; i += 2) {
        a[i] = _mm512_unpacklo_ps(in[i], in[i + 1]);
        a[i + 1] = _mm512_unpackhi_ps(in[i], in[i + 1]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4) {
        b[i] = _mm512_shuffle_ps(a[i], a[i + 2], 0x44);
        b[i + 1] = _mm512_shuffle_ps(a[i], a[i + 2], 0xee);
        b[i + 2] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0x44);
        b[i + 3] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0xee);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        a[i] = _mm512_shuffle_f32x4(b[i], b[i + 4], 0x44);
        a[i + 4] = _mm512_shuffle_f32x4(b[i], b[i + 4], 0xee);
        a[i + 8] = _mm512_shuffle_f32x4(b[i + 8], b[i + 12], 0x44);
        a[i + 12] = _mm512_shuffle_f32x4(b[i + 8], b[i + 12], 0xee);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        out[i] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0x88);
        out[i + 4] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0xdd);
        out[i + 8] = _mm512_shuffle_f32x4(a[i + 4], a[i + 12], 0x88);
        out[i + 12] = _mm512_shuffle_f32x4(a[i + 4], a[i + 12], 0xdd);
    }
}
struct Prefix {
    V z[16];
    template <bool Last> inline void step(const V *old, const Net &net, V x, V *out) {
        V a[16];
#pragma GCC unroll 16
        for (int i = 0; i < 16; i++)
            a[i] = x * net.a[i];
#pragma GCC unroll 16
        for (int j = 0; j < 16; j++) {
#pragma GCC unroll 16
            for (int i = 0; i < 16; i++)
                a[i] += net.R[j][i] * old[j];
        }
#pragma GCC unroll 16
        for (int i = 0; i < 16; i++)
            out[i] = Last ? a[i] : _mm512_max_ps(a[i], V{});
    }
    inline void setup(const Packed &x, const Net &net, Work &cost) {
        V h[2][16];
        for (int i = 0; i < 16; i++)
            z[i] = net.start(x.x[0][i], x.x[1][i], x.x[2][i]);
        cost.used += 16 * 96;
        if (x.first == 2)
            return;
        for (auto &v : z)
            v = _mm512_max_ps(v, V{});
        transpose(h[0], z);
        int used = 0;
        for (int t = 3; t <= x.first; t++) {
            auto *old = h[(t - 1) & 1];
            for (int j = 0; j < 16; j++)
                used += __builtin_popcount(positive(old[j]));
            V A = _mm512_loadu_ps(x.x[t]);
            if (t == x.first)
                step<true>(old, net, A, h[t & 1]);
            else
                step<false>(old, net, A, h[t & 1]);
        }
        cost.used += 16 * (32 * (x.first - 2) + used);
        cost.extra += 16 * (256 * (x.first - 2) - used);
        cost.active += used;
        transpose(z, h[x.first & 1]);
    }
};

struct Line {
    const Net &w;
    const Cell &row;
    Work &cost;
    const int limit;
    int k = int(row.k), i = int(row.i), j = int(row.j);
    float u = row.x[k], h = row.high;
    Window mass[3]{};

    inline V prefix() {
        cost.reserve(96 + 288 * (k - 2), limit);
        V z = w.start(row.x[0], row.x[1], row.x[2]);
        cost.used += 96;
        for (int t = 3; t <= k; t++) {
            auto mask = positive(z);
            cost.charge<16>(mask);
            cost.used += 16;
            z = project(w.DR, z, mask) + w.a * float(row.x[t]);
        }
        return z;
    }
    template <int N>
    inline void layer(V &start, V &slope, const V *m, KnotList &in, KnotList &out, bool input) {
        V z = start, d = slope;
        unsigned open = positive(z) | (_mm512_cmp_ps_mask(z, V{}, _CMP_EQ_OQ) & positive(d));
        cost.reserve(16 + 32 * N, limit);
        const V *diag = N == 16 ? w.DR : w.DO;
        cost.charge<N>(open);
        start = project(diag, z, open);
        if (input) {
            slope = N == 16 ? w.sR : w.sO;
            unsigned off = 65535u ^ open;
            cost.used += N * __builtin_popcount(off);
            cost.saved += N * __builtin_popcount(open);
            while (off) {
                int a = pop(off);
                slope -= w.a[a] * m[a];
            }
        } else {
            slope = project(diag, d, open);
            cost.used += N * __builtin_popcount(open);
            cost.extra += N * (16 - __builtin_popcount(open));
        }
        int count = 0;
        float l = u;
        for (int p = 0; p <= in.n; p++) {
            float r = in.x[p];
            V last = z + (r - l) * d;
            unsigned cross = (positive(z) ^ positive(last)) &
                             _mm512_cmp_ps_mask(last, V{}, _CMP_NEQ_OQ) &
                             _mm512_cmp_ps_mask(z, V{}, _CMP_NEQ_OQ);
            int n = __builtin_popcount(cross);
            if (count + n >= NMAX)
                throw Overflow{};
            cost.reserve(33 + n * (N + 5) + (n * (n - 1)) / 2, limit);
            cost.used += 33 + n * (input ? 5 : N + 5);
            if (input)
                cost.saved += n * N;
            cost.roots += n;
            int ids[16];
            int first = count;
            while (cross) {
                int g = pop(cross);
                float x = std::clamp(l - z[g] / d[g], l, r);
                int q = count++;
                while (q > first && x < out.x[q - 1]) {
                    out.x[q] = out.x[q - 1];
                    ids[q - first] = ids[q - first - 1];
                    q--;
                    cost.used++;
                }
                ids[q - first] = g;
                out.x[q] = x;
            }
            for (int q = first; q < count; q++) {
                int g = ids[q - first];
                out.g[q] = input ? (N == 16 ? w.AR[g] : w.AO[g]) : std::abs(d[g]) * m[g];
                if constexpr (N == 16) {
                    out.basis[q] = g;
                    out.gain[q] = std::abs(d[g]);
                }
            }
            if (p == in.n)
                break;
            V change = in.g[p];
            int origin = in.basis[p];
            while (p + 1 < in.n && in.x[p + 1] == r) {
                cost.reserve(16, limit);
                cost.used += 16;
                change += in.g[++p];
                origin = -1;
            }
            unsigned exact = _mm512_cmp_ps_mask(last, V{}, _CMP_EQ_OQ);
            V d1 = d + change;
            if (exact) {
                V diff = _mm512_max_ps(d1, V{}) - _mm512_min_ps(d, V{});
                change = _mm512_mask_mov_ps(change, exact, diff);
            }
            unsigned use = (positive(last) | exact) & _mm512_cmp_ps_mask(change, V{}, _CMP_NEQ_OQ);
            cost.reserve(32 + 16 * N + (exact ? 48 : 0), limit);
            cost.used += 16 + (exact ? 48 : 0);
            if constexpr (N == 16)
                out.basis[count] = -1;
            // A new hinge carries just one column. Remove closed paths from the two-step product.
            if (origin >= 0 && !exact && __builtin_popcount(use) > 8) {
                V base = N == 16 ? w.RR[in.basis[p]] : w.OR[in.basis[p]];
                unsigned no = 65535u ^ use;
                cost.used += 16 + N * __builtin_popcount(no);
                cost.saved += N * (__builtin_popcount(use) - 1);
                cost.used += N;
                V delta = base * in.gain[p];
                while (no) {
                    int g = pop(no);
                    delta -= m[g] * change[g];
                }
                out.g[count] = delta;
            } else {
                cost.charge<N>(use);
                out.g[count] = project(N == 16 ? w.DR : w.DO, change, use);
            }
            out.x[count++] = r;
            z = last;
            d = d1;
            l = r;
        }
        out.n = count;
        out.x[count] = h;
    }
    inline unsigned defeats(V z, int q) {
        V y = lane(z, q);
        return (_mm512_cmp_ps_mask(z, y, _CMP_GT_OQ) |
                _mm512_mask_cmp_ps_mask((1u << q) - 1, z, y, _CMP_EQ_OQ)) &
               1023;
    }
    inline void interval(float L, float R, V v, V t, int &band) {
        int labels[3]{j, k, i};
        float cut[4]{u, float(row.x[j]), float(row.x[i]), h};
        cost.pieces++;
        while (band < 3) {
            float a = max(L, cut[band]), b = min(R, cut[band + 1]);
            cost.used += 24;
            if (a < b) {
                int q = labels[band];
                unsigned x = defeats(v, q), y = defeats(t, q);
                if (!(x & y)) {
                    unsigned bad = x | y;
                    cost.used += 7 * __builtin_popcount(bad);
                    while (bad) {
                        int g = pop(bad);
                        float d = v[g] - v[q];
                        float root = L + (R - L) * (d / (d + (t[q] - t[g])));
                        if (x >> g & 1)
                            a = max(a, root);
                        else
                            b = min(b, root);
                    }
                    mass[band].add(a, b, cost);
                }
            }
            if (R < cut[band + 1])
                break;
            ++band;
        }
    }
    inline void finish() {
        for (auto &m : mass)
            m.finish(cost);
    }
    void exact(KnotList *lists, V arg, int first) {
        V z = arg, s = w.a;
        cost.reserve((k - first) * 288, limit);
        for (int t = first + 1; t <= k; t++) {
            unsigned mask = positive(z);
            cost.charge<16>(mask);
            z = project(w.DR, z, mask) + w.a * float(row.x[t]);
            cost.used += 16;
        }
        lists[0].n = 0;
        lists[0].x[0] = h;
        int a = 0;
        for (int t = k; t < 9; t++) {
            layer<16>(z, s, w.R, lists[a], lists[a ^ 1], t == k);
            cost.reserve(16, limit);
            cost.used += 16;
            z += w.a * float(row.x[t + 1]);
            a ^= 1;
        }
        auto &out = lists[a ^ 1];
        layer<10>(z, s, w.O, lists[a], out, k == 9);
        cost.reserve(150 * (out.n + 3) + 80, limit);
        int band = 0;
        float l = u;
        for (int p = 0; p <= out.n; p++) {
            float r = out.x[p];
            V t = z + (r - l) * s;
            cost.used += 11;
            interval(l, r, z, t, band);
            if (p < out.n) {
                s += out.g[p];
                cost.used += 10;
            }
            z = t;
            l = r;
        }
        finish();
    }
};
using Clock = std::chrono::steady_clock;
} // namespace

extern "C" uint64_t calculate(const double *w, int len, const Cell *tab, int n, int cap,
                              const Packed *blocks, double *output, double *raw) {
    auto start = Clock::now();
    KnotList lists[2];
    for (int b = 0; b < len; b++) {
        Net net(w + 432 * b);
        Work cost;
        cost.used = SETUP + n * GEOM;
        double num = 0., den = 0.;
        int p = 0, partial = 0;
        Prefix pref;
        for (; p < n; p++) {
            if ((p & 15) == 0 && p + 16 <= n) {
                if (cost.spent() + 16 * (96 + (blocks[p / 16].first - 2) * 288) > cap)
                    break;
                pref.setup(blocks[p / 16], net, cost);
            }
            const auto &c = tab[p];
            int prior = cost.spent();
            Line line{net, c, cost, cap};
            try {
                if (p < n / 16 * 16)
                    line.exact(lists, pref.z[p % 16], blocks[p / 16].first);
                else
                    line.exact(lists, line.prefix(), line.k);
            } catch (Overflow &) {
                partial = cost.spent() - prior;
                break;
            }
            for (int q = 0; q < 3; q++) {
                double g = line.mass[q].total / c.z;
                num += c.w[q] * g;
                if (raw)
                    raw[4 * (b * n + p) + q] = g;
            }
            den += c.den;
            if (raw)
                raw[4 * (b * n + p) + 3] = cost.spent() - prior;
        }
        if (cost.spent() > cap)
            __builtin_trap();
        double d[FIELDS] = {den > 0 ? std::clamp(num / den, 0., 1.) : .1,
                            double(cost.spent()),
                            double(p),
                            double(cost.extra),
                            double(cost.roots),
                            double(cost.pieces),
                            double(cost.active),
                            double(partial),
                            double(cost.saved),
                            den};
        std::memcpy(output + FIELDS * b, d, sizeof(d));
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
