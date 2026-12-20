// Integrate x at the last of the three leading slots. All arrays use float64.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace {
using Vec = std::array<double, 16>;
struct Jump {
    double x;
    Vec v;
};
using List = std::vector<Jump>;
struct Root {
    double x;
    int col;
};

inline int pop(unsigned &s) {
    int r = __builtin_ctz(s);
    s &= s - 1;
    return r;
}

template <int cmp> inline unsigned mask(const Vec &a, double x = 0.) {
#ifdef __AVX512F__
    const auto b = _mm512_set1_pd(x);
    return unsigned(_mm512_cmp_pd_mask(_mm512_loadu_pd(a.data()), b, cmp)) |
           unsigned(_mm512_cmp_pd_mask(_mm512_loadu_pd(a.data() + 8), b, cmp)) << 8;
#else
    unsigned s = 0;
    for (int r = 0; r < 16; r++) {
        bool v = cmp == 0 ? a[r] == x : cmp == 1 ? a[r] < x : a[r] > x;
        s |= unsigned(v) << r;
    }
    return s;
#endif
}
inline unsigned positive(const Vec &a) { return mask<30>(a); }
inline unsigned negative(const Vec &a) { return mask<1>(a); }
inline unsigned zero(const Vec &a) { return mask<0>(a); }

struct Model {
    const double *a, *r, *o;
    Vec first[2]{};
    Model(const double *a, const double *r, const double *o) : a(a), r(r), o(o) {
        for (int h = 0; h < 16; h++)
            for (int u = 0; u < 16; u++)
                first[a[h] > 0][u] += a[h] * r[16 * h + u];
    }
};

struct Integral {
    const Model &w;
    const double *x;
    int i, j, k;
    long left;
    bool angular, charge_all;
    int dense = 0, roots = 0, pieces = 0, arcs = 0;
    double mass[3]{};

    void charge(int n) {
        if (left < n)
            throw 0;
        left -= n;
        dense += n;
    }
    template <int R, bool Both = false>
    void multiply(const double *matrix, Vec &a, Vec &b, const Vec &c, const Vec &d, unsigned active) {
        auto count = charge_all ? 16 : __builtin_popcount(active);
        charge(16 + (1 + int(Both)) * R * count);
        dense += (1 + int(Both)) * R * (16 - count) - 16;
        for (int u = 0; u < R; u++) {
            a[u] = 0;
            if constexpr (Both)
                b[u] = 0;
        }
        while (active) {
            int h = pop(active);
            const double *m = matrix + R * h;
            for (int u = 0; u < R; u++) {
                a[u] += c[h] * m[u];
                if constexpr (Both)
                    b[u] += d[h] * m[u];
            }
        }
    }

    // ReLU sends a single column at each new zero and masks inherited jumps.
    template <int R> void step(Vec &c, Vec &d, List &ev, List &out, const double *matrix, double bound) {
        out.clear();
        double lo = x[k];
        Vec z = c, s = d;
        unsigned open = positive(z);
        if (auto exact = zero(z))
            open |= exact & positive(s);
        multiply<R, true>(matrix, c, d, z, s, open);
        for (size_t l = 0; l <= ev.size(); l++) {
            const double hi = l == ev.size() ? bound : ev[l].x;
            charge(33);
            Vec next;
            for (int r = 0; r < 16; r++)
                next[r] = z[r] + (hi - lo) * s[r];
            unsigned crossings = (positive(z) & negative(next)) | (negative(z) & positive(next));
            Root a[16];
            int n = 0;
            while (crossings) {
                charge(4 + R);
                int h = pop(crossings);
                double point = lo - z[h] / s[h];
                int p = n++;
                while (p && a[p - 1].x > point) {
                    charge(1);
                    a[p] = a[p - 1];
                    --p;
                }
                a[p] = {point, h};
            }
            roots += n;
            for (int p = 0; p < n; p++) {
                int h = a[p].col;
                Jump &b = out.emplace_back();
                b.x = a[p].x;
                for (int u = 0; u < R; u++)
                    b.v[u] = std::abs(s[h]) * matrix[R * h + u];
            }
            if (l == ev.size())
                break;
            charge(16);
            Vec jump = ev[l].v;
            // There is just one left and one right limit at a shared knot.
            while (l + 1 < ev.size() && ev[l + 1].x == hi) {
                ++l;
                charge(16);
                for (int u = 0; u < 16; u++)
                    jump[u] += ev[l].v[u];
            }
            Vec delta = jump;
            if (auto tied = zero(next)) {
                while (tied) {
                    int u = pop(tied);
                    delta[u] = std::max(0., s[u] + delta[u]) - std::min(0., s[u]);
                }
            }
            for (int u = 0; u < 16; u++)
                s[u] += jump[u];
            auto active = ~(negative(next) | zero(delta)) & 65535u;
            Jump &b = out.emplace_back();
            b.x = hi;
            multiply<R>(matrix, b.v, b.v, delta, delta, active);
            z = next;
            lo = hi;
        }
        ev.swap(out);
    }

    static unsigned losing(const Vec &v, int q) {
        return (mask<30>(v, v[q]) & 1023u) | (mask<0>(v, v[q]) & ((1u << q) - 1));
    }

    double tail(double t) const {
        if (!angular)
            return .5 * std::erfc(t * .7071067811865475244);
        // Integrate cos(angle)^8 from atan(t) to pi/2, normalized over the half circle.
        double c = 1. / (1. + t * t);
        return (std::atan2(1., t) - t * c * (1. + c * (2. / 3. + c * (8. / 15. + c * 16. / 35.)))) /
               3.14159265358979323846;
    }

    void finish(double &m, double a, double b) {
        charge(angular ? 45 : 25);
        ++arcs;
        m += tail(a) - tail(b);
    }

    void read(Vec &v, Vec &d, const List &ev, double bound) {
        double lo = x[k];
        size_t t = 0;
        for (int a = 0; a < 3; a++) {
            int q = a == 0 ? j : a == 1 ? k : i;
            const double end = a == 0 ? x[j] : a == 1 ? x[i] : bound;
            double start = lo, last = lo;
            unsigned m = losing(v, q);
            charge(10);
            while (lo < end) {
                charge(27);
                ++pieces;
                double hi = t < ev.size() ? std::min(end, ev[t].x) : end;
                Vec r{};
                for (int u = 0; u < 10; u++)
                    r[u] = v[u] + (hi - lo) * d[u];
                unsigned n = losing(r, q);
                // A rival ahead at both ends rules out this piece.
                if (!(m & n)) {
                    double l = lo, h = hi;
                    for (unsigned x = m; x;) {
                        charge(6);
                        int g = pop(x);
                        double a = v[g] - v[q];
                        l = std::max(l, lo + (hi - lo) * a / (a + (r[q] - r[g])));
                    }
                    for (unsigned x = n; x;) {
                        charge(6);
                        int g = pop(x);
                        double a = r[g] - r[q];
                        h = std::min(h, hi - (hi - lo) * a / (a + (v[q] - v[g])));
                    }
                    if (l < h) {
                        if (last != l) {
                            if (start < last)
                                finish(mass[a], start, last);
                            start = l;
                        }
                        last = h;
                    }
                }
                if (t < ev.size() && hi == ev[t].x) {
                    charge(10);
                    for (int u = 0; u < 10; u++)
                        d[u] += ev[t].v[u];
                    ++t;
                }
                lo = hi;
                v = r;
                m = n;
            }
            if (start < last)
                finish(mass[a], start, last);
        }
        charge(angular ? 46 : 26);
        double prob = tail(x[k]) - tail(bound);
        for (auto &m : mass)
            m /= prob;
    }

    void solve(double bound, List &ev, List &next) {
        Vec c{}, d{}, z;
        charge(17);
        for (int u = 0; u < 16; u++)
            c[u] = w.first[x[0] > 0][u] * x[0];
        for (int t = 1; t < k; t++) {
            charge(16);
            for (int u = 0; u < 16; u++)
                z[u] = c[u] + w.a[u] * x[t];
            multiply<16>(w.r, c, c, z, z, positive(z));
        }
        charge(16);
        for (int u = 0; u < 16; u++) {
            c[u] += w.a[u] * x[k];
            d[u] = w.a[u];
        }
        ev.clear();
        for (int t = k; t < 9; t++) {
            step<16>(c, d, ev, next, w.r, bound);
            charge(16);
            for (int u = 0; u < 16; u++)
                c[u] += w.a[u] * x[t + 1];
        }
        step<10>(c, d, ev, next, w.o, bound);
        read(c, d, ev, bound);
    }
};
} // namespace

extern "C" void sweep(int n, double bound, const double *a, const double *r, const double *o, const double *x,
                      const int32_t *id, long budget, double *out, int mode) {
    const Model w{a, r, o};
    List events, next;
    events.reserve(64);
    next.reserve(64);
    for (int h = 0; h < n; h++) {
        Integral s{w, x + 10 * h, id[3 * h], id[3 * h + 1], id[3 * h + 2], budget,
                   bool(mode & 1), bool(mode & 2)};
        try {
            s.solve(bound, events, next);
        } catch (int) {
            return;
        }
        std::copy(s.mass, s.mass + 3, out);
        out[3] = budget - s.left;
        out[4] = s.dense;
        out[5] = s.roots;
        out[6] = s.pieces;
        out[7] = s.arcs;
        budget = s.left;
        out += 8;
    }
}
