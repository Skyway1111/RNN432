// All rival margins on the line through the latest of the top three positions.
#include "flow_kernel.h"
using Model = Layers<true>;
namespace {
constexpr int setup = 8192, geometry = 650, dot = 256 + 48, limit = 256;
struct Normal {
    struct Cell {
        double q, p;
    } cell[257];
    Normal() {
        for (int i = 0; i <= 256; i++) {
            double x = (i - 128) / 16.;
            cell[i] = {.5 * std::erfc(.7071067811865475 * x), .3989422804014327 * std::exp(-.5 * x * x)};
        }
    }
    // Fourth-order expansion of the normal survival function at the nearest knot.
    double operator()(float t) const {
        int i = int(std::nearbyint(t * 16.f));
        double x = i / 16., z = t - x;
        auto &a = cell[128 + i];
        return a.q - a.p * z * (1 + z * (-x * .5 + z * ((x * x - 1.) / 6. + z * x * (3. - x * x) / 24.)));
    }
};
const Normal tail;
struct Knots {
    V jump[limit];
    float x[limit];
    int n;
};
struct Row {
    float x[10], a, b, k, high, scale, w[3], prob[3];
};
struct Weights : Model {
    V col[2][16];
    explicit Weights(const double *w) : Model(w) {
        for (int j = 0; j < 16; j++)
            for (int i = 0; i < 16; i++) {
                col[0][j][i] = w[16 + 16 * i + j];
                col[1][j][i] = i < 10 ? w[272 + 16 * i + j] : 0;
            }
    }
};
static_assert(sizeof(Row) == 21 * sizeof(float));
struct Stats {
    int paid, done;
};
inline int pop(unsigned &q) {
    int j = __builtin_ctz(q);
    q &= q - 1;
    return j;
}
inline V right(V z, V v) {
    return z == 0 ? relu(v) : gate(z, v);
}
struct Solve {
    const Weights &w;
    const Row &r;
    Stats &s;
    int cap;
    // Each zero adds one change in slope. Propagate older changes through the gate too.
    bool layer(V &c, V &d, const Knots &in, Knots &out, int t) const {
        bool last = t == 9;
        const V *M = last ? w.o : w.r, *col = w.col[last];
        V z = c, v = d;
        s.paid += 2 * dot + 64;
        s.paid += 50 + in.n * (dot + 98);
        if (s.paid > cap)
            return false;
        c = shuffled(M, relu(z), last ? V{} : w.a * r.x[t + 1]);
        V g = right(z, d);
        d = shuffled(M, g, V{});
        int n = 0;
        float left = r.x[int(r.k)];
        for (int i = 0; i <= in.n; i++) {
            float end = i == in.n ? r.high : in.x[i];
            V y = z + v * (end - left);
            unsigned mask = bits<_CMP_LT_OQ>(z * y);
            if (mask) {
                int count = __builtin_popcount(mask);
                s.paid += 22 * count;
                if (n + count >= limit || s.paid + count * (count - 1) / 2 > cap)
                    return false;
                int start = n;
                do {
                    int j = pop(mask);
                    float x = std::clamp(left - z[j] / v[j], left, end);
                    int p = n++;
                    while (p > start && out.x[p - 1] > x) {
                        out.x[p] = out.x[p - 1];
                        out.jump[p] = out.jump[p - 1];
                        --p;
                        ++s.paid;
                    }
                    out.x[p] = x;
                    out.jump[p] = col[j] * std::abs(v[j]);
                } while (mask);
            }
            if (i == in.n)
                break;
            V jump = in.jump[i];
            while (i + 1 < in.n && in.x[i + 1] == end)
                jump += in.jump[++i];
            V post = gate(y, jump);
            unsigned ties = bits<_CMP_EQ_OQ>(y);
            if (ties)
                post = y == 0 ? relu(v + jump) - negative(v) : post;
            v += jump;
            if (n >= limit)
                return false;
            out.x[n] = end;
            out.jump[n++] = shuffled(M, post, V{});
            left = end;
            z = y;
        }
        out.n = n;
        return true;
    }
    // Within each label interval intersect the nine half-lines where its logit wins.
    bool read(V y, V v, const Knots &in, float *mass) const {
        // Two label boundaries add two pieces. Reserve every possible clipping and CDF.
        int count = 3 + in.n;
        if (s.paid + 96 + 192 * count > cap)
            return false;
        s.paid += 96 + 40 * count + 16 * in.n;
        float x = r.x[int(r.k)];
        int i = 0;
        for (int a = 0; a < 3; a++) {
            int q = a == 0 ? r.b : a == 1 ? r.k : r.a;
            float bound = a == 0 ? r.x[int(r.b)] : a == 1 ? r.x[int(r.a)] : r.high;
            float start = x, stop = x;
            double hit = 0;
            unsigned u = ahead(y - at(y, q), q);
            auto add = [&]() {
                if (stop > start) {
                    hit += tail(start) - tail(stop);
                    s.paid += 42;
                }
            };
            while (x < bound) {
                float end = i == in.n ? bound : std::min(in.x[i], bound);
                V z = y + v * (end - x);
                unsigned b = ahead(z - at(z, q), q);
                if (!(b & u)) {
                    float l = x, h = end;
                    unsigned mask = u | b;
                    if (mask) {
                        s.paid += 7 * __builtin_popcount(mask);
                        float yq = y[q], zq = z[q];
                        do {
                            int j = pop(mask);
                            float a = y[j] - yq, den = a + (zq - z[j]);
                            float root = x + (end - x) * (a / den);
                            if (u & (1u << j))
                                l = std::max(l, root);
                            else
                                h = std::min(h, root);
                        } while (mask);
                    }
                    if (l < h) {
                        if (l != stop) {
                            add();
                            start = l;
                        }
                        stop = h;
                    }
                }
                x = end;
                y = z;
                u = b;
                if (i < in.n && x == in.x[i])
                    v += in.jump[i++];
            }
            add();
            mass[a] = std::clamp(float(hit * r.scale), 0.f, r.prob[a]);
        }
        return true;
    }
    bool solve(Knots *b, float *mass) const {
        int k = int(r.k);
        s.paid += 48 + (k - 1) * (dot + 32);
        if (s.paid > cap)
            return false;
        V z = w.start(r.x[0], r.x[1]);
        for (int t = 2; t <= k; t++) {
            z = w.step(z, r.x[t]);
        }
        V v = w.a;
        b[k & 1].n = 0;
        for (int t = k; t <= 9; t++)
            if (!layer(z, v, b[t & 1], b[(t + 1) & 1], t))
                return false;
        return read(z, v, b[0], mass);
    }
};
} // namespace
extern "C" double sweep(const double *v, const Row *grid, int n, int cap, Stats *stats) {
    Weights w(v);
    Knots b[2];
    Stats s{setup + n * geometry, 0};
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) {
        float mass[3];
        auto &r = grid[i];
        if (!Solve{w, r, s, cap}.solve(b, mass)) {
            s.paid = cap;
            break;
        }
        for (int j = 0; j < 3; j++) {
            num += mass[j] * r.w[j];
            den += r.prob[j] * r.w[j];
        }
        s.done++;
    }
    *stats = s;
    return den > 0 ? num / den : .1;
}
