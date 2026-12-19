#include "flow.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Pos = std::array<int, 10>;
using Trio = std::array<int, 3>;

// Fisher-Yates permutations of a fixed moment rule, using SplitMix64.
struct Order {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    template <class It> void permute(It start, int n) {
        for (int i = n - 1; i > 0; i--)
            std::swap(start[i], start[((next() >> 32) * (i + 1)) >> 32]);
    }
};
// P. Acklam's inverse Gaussian rational coefficients.
double normal(double p) {
    if (p < .02425 || p > .97575) {
        double u = std::sqrt(-2. * std::log(std::min(p, 1 - p)));
        double a = (((((-.007784894002430293 * u - .3223964580411365) * u - 2.400758277161838) * u -
                      2.549732539343734) *
                         u +
                     4.374664141464968) *
                        u +
                    2.938163982698783);
        double b = ((((.007784695709041462 * u + .3224671290700398) * u + 2.445134137142996) * u +
                     3.754408661907416) *
                        u +
                    1.);
        return p < .5 ? a / b : -a / b;
    }
    double x = p - .5, u = x * x;
    double a =
        (((((-39.69683028665376 * u + 220.9460984245205) * u - 275.9285104469687) * u + 138.3577518672690) *
              u -
          30.66479806614716) *
             u +
         2.506628277459239);
    double b =
        (((((-54.47609879822406 * u + 161.5858368580409) * u - 155.6989798598866) * u + 66.80131188771972) *
              u -
          13.28068155288572) *
             u +
         1.);
    return x * a / b;
}
double third(double p) {
    // Newton inversion of the Beta(8,3) CDF.
    double a = std::sqrt(std::sqrt(std::sqrt(p)));
    double t = p < .5 ? a * (.62 + .22 * a * a * a) : 1. - std::cbrt((1 - p) / 120.);
    for (int j = 0; j < 7; j++) {
        double s = 1. - t, v = t * t, h = v * v * v * t;
        t -= (h * t * (1. + s * (8. + 36. * s)) - p) / (360. * h * s * s);
    }
    return t;
}
struct Grid {
    double f[3], g[3];
    explicit Grid(const Profile &r) {
        for (int k = 0; k < 3; k++) {
            f[k] = std::exp(-r.d[k + 1]);
            g[k] = std::exp(-.5 * (r.d[k] + r.d[k + 1]));
        }
    }
};
void locate(const Pos &slot, const double *u, bool upper, const Grid &law, Face &face) {
    double t = third(u[0]), p = (1. - t) * (upper ? std::sqrt(u[1]) : u[1]), q = upper ? p : 1. - t;
    double fourth = t * std::pow(u[2], 1. / 7.);
    double together = -normal(q);
    face.x[slot[0]] = face.x[slot[1]] = together;
    face.x[slot[2]] = upper ? normal(t) : -normal(p);
    face.x[slot[3]] = normal(fourth);
    for (int j = 4; j < 10; j++)
        face.x[slot[j]] = normal(fourth * u[j - 1]);
    face.a = slot[0];
    face.b = slot[1];
    face.c = slot[2];
    face.up = upper;
    face.dummy = 0;
    double left = upper ? 0. : together;
    for (int k = 0; k < 3; ++k) {
        double f = law.f[k], g = law.g[k];
        double xp = -normal(p * f * f), xq = -normal(q * f);
        face.xp[k] = xp;
        face.xq[k] = xq;
        double right = upper ? xp - xq : xq;
        double mid = upper ? normal(q * g) - normal(p * g * g) : -normal(q * g);
        face.bend[k] = (mid - left) / (right - mid);
        left = right;
    }
}
// Rotate which member is alone. Each triple supplies the six rank orders.
void roles(int m, Order &order, Pos *slot) {
    Pos perm;
    std::iota(perm.begin(), perm.end(), 0);
    order.permute(perm.begin(), 10);
    int id[2] = {0, 30 * m};
    auto add = [&](Trio x, bool up) {
        for (int z = 0; z < 3; z++) {
            auto &v = slot[id[up]++];
            unsigned used = 0;
            for (int j = 0; j < 3; j++) {
                v[j] = perm[x[(z + j) % 3]];
                used |= 1u << v[j];
            }
            int k = 3;
            for (int j = 0; j < 10; j++)
                if (!(used & (1u << j)))
                    v[k++] = j;
            order.permute(v.begin() + 3, 7);
        }
    };
    if (m == 2) {
        // Z9 plus infinity. A regular 10-triple subsystem covers upper ties.
        constexpr Trio base[] = {{0, 3, 6}, {0, 4, 9}, {0, 1, 2}, {0, 2, 5}};
        constexpr unsigned up = (1u << 0) | (1u << 3) | (1u << 12) | (1u << 5) | (1u << 25) | (1u << 27) |
                                (1u << 28) | (1u << 9) | (1u << 29) | (1u << 19);
        int n = 0;
        for (int b = 0; b < 4; ++b) {
            std::array<Trio, 9> triples;
            int count = b ? 9 : 3;
            for (int k = 0; k < count; k++) {
                auto &x = triples[k];
                for (int j = 0; j < 3; j++)
                    x[j] = base[b][j] < 9 ? (base[b][j] + k) % 9 : 9;
                std::sort(x.begin(), x.end());
            }
            std::sort(triples.begin(), triples.begin() + count);
            for (int j = 0; j < count; j++)
                add(triples[j], (up >> n++) & 1);
        }
    } else {
        constexpr Trio cycle[] = {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}, {0, 1, 5}, {0, 1, 6}, {0, 1, 7},
                                  {0, 1, 8}, {0, 2, 4}, {0, 2, 5}, {0, 2, 6}, {0, 2, 7}, {0, 3, 6}};
        constexpr int group[] = {0, 1, 0, 1, 2, 1, 2, 1, 0, 0, 2, 2};
        for (int rep = 0; rep < std::max(1, m / 8); rep++) {
            for (int a = 0; a < 12; a++) {
                if (m == 4 && !(a == 0 || a == 1 || a == 3 || a == 8 || a == 9 || a == 11))
                    continue;
                for (int k = 0; k < 10; k++) {
                    Trio x = cycle[a];
                    for (int &z : x)
                        z = (z + k) % 10;
                    add(x, m == 4 ? (a == 1 || a == 3) : group[a] == rep % 3);
                }
            }
        }
    }
}
void marginal(int n, Order &order, const Pos *slot, double *u, int decorrelate) {
    double scale = 1. / std::sqrt(double(n) * n - 1.);
    auto node = [&](int j) { return .5 + (j - .5 * (n - 1)) * scale; };
    std::vector<int> ix(n);
    std::vector<double> z(n);
    for (int j = 0; j < 9; j++) {
        std::iota(ix.begin(), ix.end(), 0);
        order.permute(ix.begin(), n);
        if (j >= 3 || !decorrelate) {
            for (int i = 0; i < n; i++)
                u[9 * i + j] = node(ix[i]);
            continue;
        }
        for (int i = 0; i < n; i++)
            z[i] = normal(node(ix[i]));
        for (int pass = 0; pass < 2; pass++) {
            double pair[10] = {}, alone[10] = {};
            for (int i = 0; i < n; i++) {
                pair[slot[i][0]] += z[i];
                pair[slot[i][1]] += z[i];
                alone[slot[i][2]] += z[i];
            }
            for (int i = 0; i < n; i++)
                z[i] -= (3. / n) * (pair[slot[i][0]] + pair[slot[i][1]] + 2. * alone[slot[i][2]]);
        }
        std::sort(ix.begin(), ix.end(), [&](int a, int b) { return z[a] < z[b]; });
        for (int i = 0; i < n; i++)
            u[9 * ix[i] + j] = node(i);
    }
}
} // namespace
extern "C" void place(int m, unsigned seed, const Profile *r, Face *out, int pro, double *points,
                      int *labels) {
    if (m != 2 && m != 4 && (m <= 0 || m % 8))
        __builtin_trap();
    int n = 45 * m, l = 30 * m;
    Order order{seed};
    Grid law[] = {Grid(r[0]), Grid(r[1])};
    std::vector<Pos> slots(n);
    std::vector<double> u(n * 9);
    roles(m, order, slots.data());
    marginal(l, order, slots.data(), u.data(), pro);
    marginal(n - l, order, slots.data() + l, u.data() + 9 * l, pro);
    std::vector<int> ix(n);
    std::iota(ix.begin(), ix.end(), 0);
    order.permute(ix.begin(), l);
    order.permute(ix.begin() + l, n - l);
    for (int i = 0; i < n; i++) {
        bool upper = i % 3 == 2;
        int k = ix[upper ? l + i / 3 : i - i / 3];
        locate(slots[k], &u[k * 9], upper, law[upper], out[i]);
        if (points)
            std::copy_n(&u[k * 9], 9, points + 9 * i);
        if (labels)
            std::copy_n(slots[k].begin(), 10, labels + 10 * i);
    }
}

namespace {
inline int cell(const Pos &v, int up, bool conditional) {
    int a = std::min(v[0], v[1]), b = std::max(v[0], v[1]);
    return 1000 * up + (conditional ? 100 * v[2] + 10 * a + b : 0);
}
void make_line(const Pos &p, bool up, const double *u, Line &g) {
    Face &f = g.f;
    double t = third(u[0]), m = (1 - t) * (up ? std::sqrt(u[1]) : u[1]), q = up ? m : 1 - t;
    double s = -normal(q), solo = up ? normal(t) : -normal(m), top = up ? s : solo;
    f.x[p[0]] = f.x[p[1]] = s;
    f.x[p[2]] = solo;
    int n = 2;
    for (int k = 0; k < 10; k++)
        if (k != p[0] && k != p[1] && k != p[2])
            f.x[k] = normal(t * u[n++]);
    f.a = p[0];
    f.b = p[1];
    f.c = p[2];
    f.up = up;
    double z = (2 * top + s) / std::sqrt(10.), e = std::erfc(z);
    double scale = 3 * std::sqrt(M_PI / 10) * std::exp(z * z) * e;
    g.z = z;
    g.inv = 1 / e;
    g.scale = scale;
    g.weight = scale * std::exp(-.5 * s * s) / (std::sqrt(2 * M_PI) * q);
}
} // namespace
extern "C" void construct(int m, unsigned seed, int conditional, Line *grid) {
    Order order{seed};
    int n = 45 * m, L = 30 * m, base = std::min(360, n);
    std::vector<Pos> p(n);
    roles(m, order, p.data());
    int count[2000] = {}, offset[2001] = {};
    std::vector<int> cells(n), ix(n), shuffle(n);
    for (int h = 0; h < n; h++)
        count[cells[h] = cell(p[h], h >= L, conditional)]++;
    for (int i = 0; i < 2000; i++)
        offset[i + 1] = offset[i] + count[i];
    for (int h = 0; h < n; h++)
        ix[offset[cells[h] + 1] - count[cells[h]]--] = h;
    std::vector<double> u(9 * n);
    for (int i = 0; i < 2000; i++) {
        int *vs = ix.data() + offset[i], len = offset[i + 1] - offset[i];
        if (!len)
            continue;
        double scale = 1. / len;
        for (int k = 0; k < 9; k++) {
            for (int j = len; j > 0; j--) {
                uint64_t x = order.next();
                int b = ((x >> 32) * j) >> 32;
                u[n * k + vs[b]] = ((j - 1) + (uint32_t(x) + .5) * 0x1p-32) * scale;
                std::swap(vs[b], vs[j - 1]);
            }
        }
    }
    std::iota(shuffle.begin(), shuffle.end(), 0);
    for (int j = 0; j < n; j += base) {
        order.permute(shuffle.data() + 2 * j / 3, 2 * base / 3);
        order.permute(shuffle.data() + L + j / 3, base / 3);
    }
    for (int j = 0; j < n; j++) {
        bool up = j % 3 == 2;
        int t = shuffle[up ? L + j / 3 : j - j / 3];
        double v[9];
        for (int k = 0; k < 9; k++)
            v[k] = u[n * k + t];
        make_line(p[t], up, v, grid[j]);
    }
}
