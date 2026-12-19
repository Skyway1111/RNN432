#include <algorithm>
#include "lanes.h"
#include <chrono>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {
using std::max;
using std::min;
constexpr unsigned READ = 1023u;
inline int pop(unsigned &m) {
    int k = __builtin_ctz(m);
    m &= m - 1;
    return k;
}
inline unsigned behind(V z, int q) {
    z = z - at(z, q);
    return (bits<_CMP_GT_OQ>(z) | (bits<_CMP_EQ_OQ>(z) & ((1u << q) - 1))) & READ;
}
constexpr double INV = .707106781186547524401;

inline double pdf(double x) {
    return .39894228040143267794 * std::exp(-.5 * x * x);
}
#ifndef DIRECT
struct Gauss {
    struct Entry {
        double a, b, c, d, e, f;
    };
    Entry table[161];
    Gauss() {
        for (int i = -80; i <= 80; i++) {
            double x = i / 16., v = pdf(x);
            table[80 + i] = {.5 * std::erfc(-INV * x),
                             v,
                             -.5 * x * v,
                             (x * x - 1) * v / 6.,
                             (3. - x * x) * x * v / 24.,
                             ((x * x - 6) * x * x + 3) * v / 120.};
        }
    }
};
const Gauss normal;
inline double cdf(double x) {
    if (!(std::abs(x) <= 5.))
        return .5 * std::erfc(-INV * x);
    double r = std::nearbyint(x * 16.);
    const auto &t = normal.table[80 + int(r)];
    double d = x - r * (1. / 16.);
    return t.a + d * (t.b + d * (t.c + d * (t.d + d * (t.e + d * t.f))));
}
#else
inline double cdf(double x) {
    return .5 * std::erfc(-INV * x);
}
#endif
struct Weights {
    V a{}, r[16]{}, o[16]{}, first[2]{};
    explicit Weights(const double *w) {
        for (int i = 0; i < 16; i++) {
            set(a, i, w[i]);
            for (int j = 0; j < 16; j++) {
                set(r[j], i, w[16 + 16 * i + j]);
                set(o[j], i, i < 10 ? w[272 + 16 * i + j] : 0.);
            }
        }
        for (int j = 0; j < 16; j++)
            first[a[j] > 0] += a[j] * r[j];
    }
};
struct Jet {
    V z{}, s{}, v{};
};
struct Knot {
    V g;
    T x, t;
};
using Chain = std::vector<Knot>;
struct Cell {
    double x[10], i, j, k, di, dj, tilt, norm, upper, w[3], weight;
};
static_assert(sizeof(Cell) == 22 * sizeof(double));
struct Limit {};
struct Work {
    int pre = 0, fan = 0, clip = 0, mass = 0, active = 0, roots = 0, pieces = 0, polygons = 0,
        pad = 0;
    int total() const { return pre + fan + clip + mass; }
};
struct Point {
    double x, y;
};
struct Polygon {
    Point q[2][20];
    int n = 4, sel = 0;
    Polygon(double l, double h) {
        q[0][0] = {l, -1};
        q[0][1] = {h, -1};
        q[0][2] = {h, 1};
        q[0][3] = {l, 1};
    }
    inline void cut(double a, double b, double c, Work &w) {
        // Keep a+b*x+c*y >= 0.
        auto *in = q[sel];
        auto *out = q[sel ^ 1];
        Point p = in[n - 1];
        double f = a + b * p.x + c * p.y;
        int m = 0;
        w.clip += 4 + 4 * n;
        for (int j = 0; j < n; j++) {
            Point z = in[j];
            double g = a + b * z.x + c * z.y;
            if ((g < 0) != (f < 0)) {
                double t = f / (f - g);
                out[m++] = {p.x + t * (z.x - p.x), p.y + t * (z.y - p.y)};
                w.clip += 8;
            }
            if (g >= 0)
                out[m++] = z;
            f = g;
            p = z;
        }
        sel ^= 1;
        n = m;
    }
    double mass(double tilt, Work &w) const {
        double sum = 0;
        const auto *in = q[sel];
        Point p = in[n - 1];
        w.polygons++;
        for (int j = 0; j < n; j++) {
            Point z = in[j];
            double dy = z.y - p.y;
            w.mass += 2;
            if (dy != 0) {
                double dx = z.x - p.x, m = .5 * (p.x + z.x), t = 1. - .5 * tilt * (p.y + z.y);
                if (dx == 0) {
                    sum += dy * t * cdf(m);
                    w.mass += 19;
                } else if (std::abs(dx) < .0005) {
                    double f = pdf(m);
                    sum += dy * (t * (cdf(m) - dx * dx * m * f / 24.) - tilt * dy * dx * f / 12.);
                    w.mass += 43;
                } else {
                    double A = cdf(p.x), B = cdf(z.x);
                    double F = p.x * A + pdf(p.x), G = z.x * B + pdf(z.x);
                    double J = (G - F) / dx;
                    double H = (.5 * (z.x * G - p.x * F + A - B) - m * (G - F)) / (dx * dx);
                    sum += dy * (t * J - tilt * dy * H);
                    w.mass += 68;
                }
            }
            p = z;
        }
        return max(0., .5 * sum);
    }
};
struct Solver {
    const Weights &w;
    const Cell &c;
    Work cost;
    int limit;
    inline void reserve(int high) const {
        if (cost.total() + high > limit)
            throw Limit{};
    }
    double mass[3]{};
    int i = int(c.i), j = int(c.j), k = int(c.k);
    T u = T(c.x[k]), h = T(c.upper);
    inline T tangent(int t) const { return T(t == i ? c.di : (t == j ? c.dj : 0.)); }
    template <int R, bool X, bool Y>
    inline Jet project(const V *A, const Jet &in, unsigned active, int &charge) {
        Jet q;
        int n = __builtin_popcount(active);
        cost.pad += R * (1 + X + Y) * (16 - n);
        cost.active += n;
        charge += 16 + R * (1 + X + Y) * n;
        while (active) {
            int j = pop(active);
            V a = A[j];
            q.z += in.z[j] * a;
            if constexpr (X)
                q.s += in.s[j] * a;
            if constexpr (Y)
                q.v += in.v[j] * a;
        }
        return q;
    }
    template <bool D> Jet prefix() {
        reserve(96 + (k - 1) * (D ? 544 : 288));
        Jet a;
        V f = w.first[c.x[0] > 0];
        a.z = T(c.x[0]) * f + T(c.x[1]) * w.a;
        if constexpr (D)
            a.v = tangent(0) * f + tangent(1) * w.a;
        cost.pre += 32 + (D ? 32 : 0);
        int start = min(i, j);
        for (int t = 2; t <= k; t++) {
            unsigned open = bits<_CMP_GT_OQ>(a.z);
            a = D && t > start ? project<16, false, true>(w.r, a, open, cost.pre)
                               : project<16, false, false>(w.r, a, open, cost.pre);
            a.z += T(c.x[t]) * w.a;
            cost.pre += 16;
            if (D && (t == i || t == j)) {
                a.v += tangent(t) * w.a;
                cost.pre += 16;
            }
        }
        a.s = w.a;
        return a;
    }
    template <int R, bool D> Jet layer(const V *A, Jet f, Chain &input, Chain &out) {
        reserve(800 + 1200 * (int(input.size()) + 1));
        out.clear();
        unsigned open = bits<_CMP_GT_OQ>(f.z) | (bits<_CMP_EQ_OQ>(f.z) & bits<_CMP_GT_OQ>(f.s));
        Jet result = project<R, true, D>(A, f, open, cost.fan);
        T left = u;
        for (size_t l = 0; l <= input.size(); l++) {
            T right = l == input.size() ? h : input[l].x;
            V z = f.z + (right - left) * f.s;
            unsigned m = (bits<_CMP_GT_OQ>(z) & bits<_CMP_LT_OQ>(f.z)) |
                         (bits<_CMP_LT_OQ>(z) & bits<_CMP_GT_OQ>(f.z));
            cost.fan += 33;
            struct Root {
                T x;
                int v;
            };
            Root list[16];
            int n = 0;
            while (m) {
                int r = pop(m);
                T x = left - f.z[r] / f.s[r];
                int a = n++;
                while (a && list[a - 1].x > x) {
                    list[a] = list[a - 1];
                    a--;
                    cost.fan++;
                }
                list[a] = {x, r};
            }
            cost.roots += n;
            for (int a = 0; a < n; a++) {
                int r = list[a].v;
                out.push_back({std::abs(f.s[r]) * A[r], list[a].x, D ? f.v[r] / f.s[r] : T(0)});
                cost.fan += R + 5 + (D ? 2 : 0);
            }
            if (l == input.size())
                break;
            const auto &event = input[l];
            unsigned use = bits<_CMP_GT_OQ>(z) & bits<_CMP_NEQ_OQ>(event.g);
            Jet jump = project<R, false, false>(A, Jet{event.g}, use, cost.fan);
            out.push_back({jump.z, right, event.t});
            f.z = z;
            f.s += event.g;
            if constexpr (D)
                f.v += event.t * event.g;
            left = right;
            cost.fan += 16 + (D ? 16 : 0);
        }

        return result;
    }
    template <bool D> Jet trace(Chain &in, Chain &out) {
        in.clear();
        Jet f = prefix<D>();
        for (int t = k; t < 9; t++) {
            f = (t - k) % 2 == 0 ? layer<16, D>(w.r, f, in, out) : layer<16, D>(w.r, f, out, in);
            f.z += T(c.x[t + 1]) * w.a;
            cost.fan += 16;
        }
        return (9 - k) % 2 == 0 ? layer<10, D>(w.o, f, in, out) : layer<10, D>(w.o, f, out, in);
    }
    void plane(const Jet &f, T left, T right, V z) {
        reserve(7600);
        double lu[4] = {double(u), c.x[j], c.x[i], double(h)}, v[4] = {0., c.dj, c.di, 0.};
        int q[3] = {j, k, i};
        for (int a = 0; a < 3; a++) {
            if (right <= lu[a] - std::abs(v[a]) || left >= lu[a + 1] + std::abs(v[a + 1]))
                continue;
            int r = q[a];
            unsigned m = behind(f.z - f.v, r), n = behind(f.z + f.v, r), p = behind(z - f.v, r),
                     s = behind(z + f.v, r);
            cost.clip += 128;
            if (m & n & p & s)
                continue;
            unsigned may = m | n | p | s;
            Polygon g(left, right);
            if (left < lu[a] + std::abs(v[a]))
                g.cut(-lu[a], 1., -v[a], cost);
            if (g.n >= 3 && right > lu[a + 1] - std::abs(v[a + 1]))
                g.cut(lu[a + 1], -1., v[a + 1], cost);
            while (g.n >= 3 && may) {
                int l = pop(may);
                double b = f.s[r] - f.s[l], c0 = f.v[r] - f.v[l], u0 = (f.z[r] - f.z[l]) - left * b;
                cost.clip += 5;
                if (b == 0 && c0 == 0 && u0 == 0 && r > l) {
                    g.n = 0;
                    break;
                }
                g.cut(u0, b, c0, cost);
            }
            if (g.n >= 3)
                mass[a] += g.mass(c.tilt, cost);
        }
    }
    struct Merge {
        T lo{}, hi{};
        inline void finish(double &value, Work &w) {
            if (hi > lo) {
                value += cdf(hi) - cdf(lo);
                w.mass += 21;
                w.polygons++;
            }
        }
        inline void add(T l, T h, double &value, Work &w) {
            if (h <= l)
                return;
            if (l != hi) {
                finish(value, w);
                lo = l;
            }
            hi = h;
        }
    };
    template <bool Y> inline void slice(const Jet f, const Chain &in, T y, T weight) {
        reserve(24 + 180 * (int(in.size()) + 3));
        int q[3] = {j, k, i};
        T cut[4] = {u, T(c.x[j] + y * c.dj), T(c.x[i] + y * c.di), h};
        T l = u;
        double p[3]{};
        Jet line = f;
        Merge part[3]{};
        cost.clip += 10;
        int a = 0;
        for (size_t t = 0; t <= in.size(); t++) {
            T r = t < in.size() ? in[t].x : h;
            V z = line.z + (r - l) * line.s;
            V vl = Y ? line.z + y * line.v : line.z, vr = Y ? z + y * line.v : z;
            cost.clip += 11 + (Y ? 20 : 0);
            cost.pieces++;
            while (a < 3) {
                int rank = q[a];
                T lb = max(l, cut[a]), rb = min(r, cut[a + 1]);
                cost.clip += 24;
                if (rb > lb) {
                    unsigned left = behind(vl, rank), right = behind(vr, rank);
                    if (!(left & right)) {
                        for (unsigned m = left | right; m;) {
                            int g = pop(m);
                            T delta = vl[g] - vl[rank];
                            T root = l + (r - l) * delta / (delta + vr[rank] - vr[g]);
                            if (left & (1u << g))
                                lb = max(lb, root);
                            else
                                rb = min(rb, root);
                            cost.clip += 7;
                        }
                        part[a].add(lb, rb, p[a], cost);
                    }
                }
                if (cut[a + 1] > r)
                    break;
                a++;
            }
            if (t == in.size())
                break;
            line.z = z;
            line.s += in[t].g;
            if constexpr (Y)
                line.v += in[t].t * in[t].g;
            cost.clip += 10 + (Y ? 10 : 0);
            l = r;
        }
        for (int r = 0; r < 3; r++) {
            part[r].finish(p[r], cost);
            mass[r] += weight * p[r];
        }
    }
    void read(Jet f, const Chain &input, int flags) {
        if (flags == 4) {
            slice<false>(f, input, 0, 1);
            return;
        }
        if (flags == 5) {
            T y = T(.57735026918962576451);
            slice<true>(f, input, -y, T(.5 * (1. + y * c.tilt)));
            slice<true>(f, input, y, T(.5 * (1. - y * c.tilt)));
            return;
        }
        if (flags == 6) {
            T y = T(.77459666924148337704);
            slice<true>(f, input, -y, T(5. / 18. * (1. + y * c.tilt)));
            slice<false>(f, input, 0, T(4. / 9.));
            slice<true>(f, input, y, T(5. / 18. * (1. - y * c.tilt)));
            return;
        }
        T x = u;
        for (size_t l = 0; l <= input.size(); l++) {
            reserve(7700);
            T next = l == input.size() ? h : input[l].x;
            V z = f.z + (next - x) * f.s;
            cost.clip += 22;
            cost.pieces++;
            if (next > x)
                plane(f, x, next, z);
            if (l == input.size())
                break;
            f.z = z;
            f.s += input[l].g;
            f.v += input[l].t * input[l].g;
            cost.clip += 20;
            x = next;
        }
    }
    template <bool D> Jet fixed() {
        Jet f = prefix<D>();
        T v = T(.5 * (c.x[i] + c.x[j])) - u;
        reserve(16 + (10 - k) * 850);
        for (int t = k; t < 10; t++) {
            unsigned active = bits<_CMP_GT_OQ>(f.z + v * f.s);
            cost.fan += 16;
            if (t == 9)
                return project<10, true, D>(w.o, f, active, cost.fan);
            f = project<16, true, D>(w.r, f, active, cost.fan);
            f.z += T(c.x[t + 1]) * w.a;
            cost.fan += 16;
        }
        return f;
    }
    template <bool D> void process(Chain &in, Chain &out, int mode) {
        int rule = D ? (mode == 5 || mode == 6 ? mode : 0) : 4;
        if (mode == 1) {
            in.clear();
            read(fixed<D>(), in, rule);
            return;
        }
        Jet f = trace<D>(in, out);
        auto &final = (9 - k) % 2 == 0 ? out : in;
        if (mode == 3) {
            f.v = V{};
            for (auto &e : final)
                e.t = 0;
        }
        read(f, final, rule);
    }
};
constexpr int SETUP = 2048, GEOM = 720, NSTAT = 14;
using Clock = std::chrono::steady_clock;
} // namespace

extern "C" uint64_t solve(const double *w, int n, const Cell *c, int m, int mode, int cap,
                          double *result, double *detail) {
    auto start = Clock::now();
    Chain in, out;
    in.reserve(64);
    out.reserve(64);
    for (int b = 0; b < n; b++) {
        Weights net(w + 432 * b);
        int work = SETUP + m * GEOM, count = 0, area = 0, partial = 0;
        double p = 0., den = 0.;
        double *record = result + b * NSTAT;
        std::fill_n(record, NSTAT, 0.);
        for (int g = 0; g < m; g++) {
            Solver s{net, c[g], {}, cap - work};
            bool active = mode != 4 && c[g].tilt > 0;
            bool stopped = false;
            try {
                if (active)
                    s.process<true>(in, out, mode);
                else
                    s.process<false>(in, out, mode);
            } catch (Limit) {
                partial = s.cost.total();
                stopped = true;
            }
            const auto &a = s.cost;
            work += a.total();
            if (work > cap)
                __builtin_trap();
            record[5] += a.pre;
            record[6] += a.fan;
            record[7] += a.clip;
            record[8] += a.mass;
            record[9] += a.active;
            record[10] += a.roots;
            record[11] += a.pieces;
            record[12] += a.polygons;
            record[13] += a.pad;
            if (stopped)
                break;
            for (int i = 0; i < 3; i++) {
                double mass = s.mass[i] / c[g].norm;
                p += mass * c[g].w[i];
                if (detail)
                    detail[4 * (m * b + g) + i] = mass;
            }
            if (detail)
                detail[4 * (m * b + g) + 3] = a.total();
            den += c[g].weight;
            count++;
            area += active;
        }
        record[0] = den > 0 ? std::clamp(p / den, 0., 1.) : .1;
        record[1] = work;
        record[2] = count;
        record[3] = area;
        record[4] = partial;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
extern "C" double lookup(double x) {
    return cdf(x);
}
