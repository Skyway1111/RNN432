#include "flow_kernel.h"
namespace {
using Model = Layers<true>;
using Anchor = Snapshot<true>;
constexpr T slope = 2;
constexpr T scaleZ = T(1.5811388300841898);
enum Index { Work, Done, Tie, Watch, Shifts, Splits, Same, Steps, Saved, Signs, Active, More, Count };
struct Point {
    V d;
    unsigned lost;
    T t;
    Point(V y, int q, T t) : d(y - at(y, q)), lost(ahead(d, q)), t(t) {}
    T range() const { return -minimum(d, READ); }
    T lead(int q) const { return -maximum(d, READ ^ (1u << q)); }
};
constexpr int BASE = TIE + 32, TRY = SHIFT + 64, SCAN = 16;
inline int pay(int t) { return TRY + 288 * (9 - t); }
inline int credit(V z, int lanes) { return 256 - lanes * __builtin_popcount(bits<_CMP_GT_OQ>(z)); }

template <bool trace> struct Path {
    const Model &w;
    const Line &a;
    const Plan &b;
    const Anchor &anchor;
    int p, q, r, i, j, start;
    int *c;
    Path(const Model &w, const Line &a, const Plan &b, const Anchor &base, int right, int *c)
        : w(w), a(a), b(b), anchor(base), c(c) {
        auto &g = a.f;
        q = right ? g.b : g.a;
        p = g.up ? (right ? g.a : g.b) : g.c;
        r = g.up ? g.c : (right ? g.a : g.b);
        i = min(p, q);
        j = max(p, q);
        start = max(1, i);
    }
    T survival(T t) const { return std::erfc(T(a.z) + scaleZ * a.scale * t) * a.inv; }
    Point step(Anchor &s, T t, int k, V z) const {
        c[Work] += pay(k);
        c[Steps] += 9 - k;
        s.pre[k] = z;
        T shift = t * a.scale * (i == p ? 1 : slope);
        for (int l = k + 1; l < 10; l++) {
            if constexpr (trace)
                c[Active] += credit(z, 16);
            z = w.step(z, T(a.f.x[l]) + (l == j ? shift : T(0)));
            s.pre[l] = z;
        }
        if constexpr (trace)
            c[Active] += credit(z, 10);
        return Point(w.apply(w.o, relu(z), V{}), q, t);
    }
    Point move(Anchor &s, T t) const {
        T d = t * a.scale;
        V z = i == 0 ? w.start(T(a.f.x[0]) + d * (p == 0 ? slope : 1),
                               T(a.f.x[1]) + (j == 1 ? d * (p == 1 ? slope : 1) : 0))
                     : anchor.pre[i] + w.a * (d * (i == p ? slope : 1));
        return step(s, t, start, z);
    }
    // Probability of entering minus probability of exiting. Interior terms telescope.
    T region(const Point &l, const Point &h) const {
        unsigned x = l.lost, y = h.lost;
        if ((x & y) || !(x | y))
            return 0;
        V d = l.d - h.d;
        V rt = ratio((x | y) & bits<_CMP_NEQ_OQ>(d), l.d, d);
        T u = x ? maximum(rt, x) : 0, v = y ? minimum(rt, y) : 1;
        if (u > v || (u == v && x && y))
            return 0;
        return (x ? survival(l.t + (h.t - l.t) * u) : T(0)) - (y ? survival(l.t + (h.t - l.t) * v) : T(0));
    }
    T integrate(const Point &l, const Point &h, const Anchor &u, const Anchor &v, bool refine) const {
        T coarse = region(l, h);
        if (!refine || (l.lost & h.lost) || !(l.lost | h.lost))
            return coarse;
        int k = start;
        T mid = (l.t + h.t) * T(.5);
        bool zero = i == 0 && a.f.x[0] < 0 && a.f.x[0] + h.t * a.scale * (p == 0 ? slope : 1) >= 0;
        if (!zero && b.splits > 0) {
            for (; k < 10; k++) {
                ++c[Signs];
                c[Work] += SCAN;
                if (bits<_CMP_GT_OQ>(u.pre[k]) != bits<_CMP_GT_OQ>(v.pre[k]))
                    break;
            }
            c[Saved] += k - start;
            if (k == 10) {
                ++c[Same];
                return coarse;
            }
        }
        ++c[Splits];
        Anchor tmp;
        auto m = zero || b.splits < 0 ? move(tmp, mid) : step(tmp, mid, k, T(.5) * (u.pre[k] + v.pre[k]));
        T fine = region(l, m) + region(m, h);
        return fine + (fine - coarse) * b.gain;
    }
    T solve(float *out) const {
        const bool up = a.f.up;
        const float *knots = b.knots[up];
        Point l(anchor.y, q, 0);
        int k = 0, stop = 0;
        T value = !l.lost;
        if (!l.lost && b.skip >= 0) {
            ++c[Tie];
            T bound = b.tied * (!up && p < q ? T(.5) : T(1));
            if (b.tied < 0 || (p != 9 && l.lead(q) > bound * l.range())) {
                if (out)
                    out[1] = 1;
                return 1;
            }
            ++c[Watch];
            k = int(b.skip);
        }
        Anchor endpoints[2];
        const Anchor *prev = &anchor;
        for (; k < int(b.n); k++) {
            auto &s = endpoints[k & 1];
            ++c[Shifts];
            Point h = move(s, knots[k]);
            value += integrate(l, h, *prev, s, k < std::abs(b.splits));
            if (!h.lost) {
                T threshold = b.follow / (1 + b.decay * (h.t - knots[0]));
                bool more = h.lead(q) <= threshold * h.range();
                if (!more && b.falling > 0) {
                    V extrap = h.d + (T(b.falling) / (h.t - l.t)) * (h.d - l.d);
                    more = b.rule == 1   ? (bits<_CMP_GT_OQ>(extrap) & READ) != 0
                           : b.rule == 0 ? extrap[r] > 0
                                         : (extrap[r] > 0 || extrap[p] > 0);
                }
                stop = k + 2;
                if (!more)
                    break;
                if (k + 1 < int(b.n))
                    ++c[More];
            } else
                stop = 0;
            l = h;
            prev = &s;
        }
        if (out)
            out[1] = stop;
        return std::clamp(value, T(0), T(1));
    }
};

template <bool trace>
double run(const double *v, const Line *grid, int n, const Plan &b, int cap, int *c, float *record) {
    Model w(v);
    c[Work] = SETUP + n * GEOM;
    double answer = 0, total = 0;
    Anchor anchor;
    for (int h = 0; h < n; h++) {
        auto &a = grid[h];
        auto &g = a.f;
        int count = int(b.n), split = min(count, int(std::abs(b.splits)));
        int i0 = std::min(int(g.a), int(g.up ? g.b : g.c)), i1 = std::min(int(g.b), int(g.up ? g.a : g.c));
        int reserve = BASE + (count + split) * (pay(max(1, i0)) + pay(max(1, i1))) + 2 * split * SCAN * 10;
        if (c[Work] + reserve > cap)
            break;
        c[Work] += BASE;
        ++c[Done];
        anchor.reset(w, g);
        if constexpr (trace) {
            for (int l = 1; l < 10; l++)
                c[Active] += credit(anchor.pre[l], l == 9 ? 10 : 16);
        }
        for (int side = 0; side < 2; side++) {
            Path<trace> path(w, a, b, anchor, side, c);
            float *out = record ? record + 2 * (2 * h + side) : nullptr;
            T prob = path.solve(out);
            if (out)
                out[0] = prob;
            answer += double(a.weight) * (1 - prob);
        }
        total += a.weight;
    }
    if constexpr (trace)
        c[Active] = c[Work] - c[Active];
    return 1 - answer / (2 * total);
}
} // namespace
extern "C" void physical(const double *w, int batch, const Line *g, int n, const Plan *p, int cap, int trace,
                         int *c, double *y, float *r) {
    auto fn = trace ? run<true> : run<false>;
    for (int j = 0; j < batch; j++)
        y[j] = fn(w + 432 * j, g, n, *p, cap, c + Count * j, r ? r + 4 * n * j : nullptr);
}
