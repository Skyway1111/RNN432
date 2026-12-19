#ifdef __AVX512F__
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using std::max;
using std::min;

using Vec = double __attribute__((vector_size(64)));
struct Hidden {
    Vec a, b;
    inline double operator[](int i) const { return i < 8 ? a[i] : b[i - 8]; }
    inline Hidden scale(double x) const { return {a * x, b * x}; }
    inline Hidden madd(double x, Hidden y) const { return {a + x * y.a, b + x * y.b}; }
    inline Hidden relu() const { return {a > 0 ? a : Vec{}, b > 0 ? b : Vec{}}; }
    inline Hidden fixed(Hidden z) const { return {z.a > 0 ? a : Vec{}, z.b > 0 ? b : Vec{}}; }
};
struct Logits {
    double v[10];
    inline double lead(int q) const {
        double c = -INFINITY;
        for (int i = 0; i < 10; i++)
            if (i != q) c = max(c, v[i]);
        return v[q] - c;
    }
    inline bool wins(int q) const {
        for (int i = 0; i < 10; i++)
            if (v[i] > v[q] || (v[i] == v[q] && i < q)) return false;
        return true;
    }
    inline double spread() const {
        double h = v[0], l = v[0];
        for (int i = 1; i < 10; i++)
            h = max(h, v[i]), l = min(l, v[i]);
        return h - l;
    }
};

struct Model {
    Hidden a, r[16], sign[2];
    double o[10][16];
    Model(const double *flat) {
        memcpy(&a, flat, 16 * sizeof(double));
        memcpy(r, flat + 16, 256 * sizeof(double));
        memcpy(o, flat + 272, 160 * sizeof(double));
        for (int i = 0; i < 2; i++)
            sign[i] = step(a.scale(i ? 1. : -1.).relu(), 0.);
    }
    inline Hidden step(Hidden h, double x) const {
        Hidden z = a.scale(x);
#pragma GCC unroll 16
        for (int j = 0; j < 16; j++)
            z = z.madd(h[j], r[j]);
        return z;
    }
    inline Hidden sparse(Hidden z, double x, int &skip) const {
        Hidden out = a.scale(x);
#pragma GCC unroll 16
        for (int j = 0; j < 16; j++)
            if (z[j] > 0)
                out = out.madd(z[j], r[j]);
            else
                ++skip;
        return out;
    }
    inline Logits read(Hidden h) const {
        Logits y;
        for (int i = 0; i < 10; i++) {
            double z = 0;
#pragma GCC unroll 16
            for (int j = 0; j < 16; j++)
                z += o[i][j] * h[j];
            y.v[i] = z;
        }
        return y;
    }
};

constexpr int K = 3;
enum Mode { PRIMARY, NO_SPLIT, SECANT, DENSE, FROZEN, LEGACY };
struct Face {
    double x[10], a, b, other, upper, weight;
    double p[K], q[K], bend[K];
};
static_assert(sizeof(Face) == 24 * sizeof(double));
struct Anchor {
    Hidden pre[10];
    Logits y;
    void eval(const Model &w, const Face &f, int *skip) {
        pre[0] = w.a.scale(f.x[0]);
        pre[1] = w.sign[f.x[0] > 0].scale(std::abs(f.x[0])).madd(f.x[1], w.a);
        for (int t = 2; t < 10; t++)
            pre[t] = skip ? w.sparse(pre[t - 1], f.x[t], *skip) : w.step(pre[t - 1].relu(), f.x[t]);
        y = w.read(pre[9].relu());
    }
    Logits move(const Model &w, const Face &f, int p, int q, int k, bool frozen) const {
        int first = min(p, q);
        double xp = f.p[k - 1], xq = f.q[k - 1];
        Hidden z = pre[first].madd((first == p ? xp : xq) - f.x[first], w.a);
        Hidden h = frozen ? z.fixed(pre[first]) : z.relu();
        for (int t = first + 1; t < 10; t++) {
            z = w.step(h, t == p ? xp : (t == q ? xq : f.x[t]));
            h = frozen ? z.fixed(pre[t]) : z.relu();
        }
        return w.read(h);
    }
};

// First changed time on the chord. Earlier preactivations interpolate exactly.
struct Cut {
    int t = -1, flips = 0;
    double beta = 1.;
    Hidden x;
    void see(Hidden old, Hidden next, unsigned change, int time) {
        flips += __builtin_popcount(change);
        if (!change || t >= 0) return;
        t = time;
        for (; change; change &= change - 1) {
            int i = __builtin_ctz(change);
            beta = std::min(beta, old[i] / (old[i] - next[i]));
        }
        x = old.scale(1. - beta).madd(beta, next);
    }
    Logits evaluate(const Model &w, const Face &f, int p, int q, int k) const {
        Hidden h = x.relu();
        for (int i = t + 1; i < 10; i++) {
            double v = f.x[i];
            if (i == p || i == q) v += beta * ((i == p ? f.p[k - 1] : f.q[k - 1]) - v);
            h = w.step(h, v).relu();
        }
        return w.read(h);
    }
};
// Unroll the usual gate pattern. Each departure injects a signed correction.
struct Impulse {
    Hidden transfer[10][16], basis[4][10];
    unsigned masks[4]{};
    static unsigned bits(Hidden z) {
#ifdef __AVX512F__
        return unsigned(_mm512_cmp_pd_mask(z.a, Vec{}, _CMP_GT_OQ)) |
               (unsigned(_mm512_cmp_pd_mask(z.b, Vec{}, _CMP_GT_OQ)) << 8);
#else
        unsigned mask = 0;
        for (int i = 0; i < 16; i++)
            mask |= unsigned(z[i] > 0) << i;
        return mask;
#endif
    }
    int init(const Model &w, const Face *f, const Anchor *a, int n) {
        int votes[3][16]{}, base[3]{};
        n = min(n, 64);
        for (int j = 0; j < n; j++) {
            int ordinal = 0;
            for (int t = 0; t < 10; t++) {
                bool special = t == f[j].a || t == f[j].b || t == f[j].other;
                int id = special ? min(2, ++ordinal) : 0;
                if (t == 0) continue;
                ++base[id];
                for (int h = 0; h < 16; h++)
                    votes[id][h] += a[j].pre[t][h] > 0;
            }
        }
        for (int i = 0; i < 3; i++)
            for (int h = 0; h < 16; h++)
                if (2 * votes[i][h] >= base[i]) masks[i] |= 1u << h;
        masks[3] = bits(w.a);
        for (int h = 0; h < 16; h++)
            transfer[1][h] = w.r[h];
        for (int l = 1; l <= 9; l++) {
            if (l > 1)
                for (int h = 0; h < 16; h++) {
                    Hidden z{};
                    for (int k = 0; k < 16; k++)
                        if (masks[0] >> k & 1) z = z.madd(w.r[h][k], transfer[l - 1][k]);
                    transfer[l][h] = z;
                }
            for (int id = 0; id < 4; id++) {
                Hidden z{};
                for (int h = 0; h < 16; h++)
                    if (masks[id] >> h & 1) z = z.madd(w.a[h], transfer[l][h]);
                basis[id][l] = z;
            }
        }
        int work = 4096 + n * 10 * 40 + 8 * 16 * 16 * __builtin_popcount(masks[0]);
        for (unsigned m : masks)
            work += 9 * 16 * __builtin_popcount(m);
        return work;
    }
    Logits move(const Model &w, const Face &f, const Anchor &a, int p, int q, int k, int &work, int *counts,
                Cut *cut) const {
        int i = min(p, q), j = max(p, q);
        int r = f.upper ? f.other : (q == f.a ? f.b : f.a);
        int id = i == 0 ? 3 : (i < r ? 1 : 2);
        double dp = f.p[k - 1] - f.x[p], dq = f.q[k - 1] - f.x[q];
        double u = p == i ? dp : dq, v = p == i ? dq : dp;
        Hidden pred[10];
        pred[i] = a.pre[i].madd(u, w.a);
        for (int t = i + 1; t < 10; t++)
            pred[t] = a.pre[t].madd(u, basis[id][t - i]);
        pred[j] = pred[j].madd(v, w.a);
        for (int t = j + 1; t < 10; t++)
            pred[t] = pred[t].madd(v, basis[0][t - j]);
        work = 16 * (20 - i - j) + 16 + (9 - i) * 36 + 160 + 180;
        for (int t = i; t < 9; t++) {
            unsigned m = masks[t == i ? id : 0];
            unsigned ex = (bits(pred[t]) ^ m) | (bits(a.pre[t]) ^ m);
            if (cut) cut->see(a.pre[t], pred[t], bits(pred[t]) ^ bits(a.pre[t]), t);
            for (; ex; ex &= ex - 1) {
                int h = __builtin_ctz(ex);
                double sign = m >> h & 1 ? -1. : 1.;
                double c = max(0., sign * pred[t][h]) - max(0., sign * a.pre[t][h]);
                for (int s = t + 1; s < 10; s++)
                    pred[s] = pred[s].madd(c, transfer[s - t][h]);
                work += 10 + 16 * (9 - t);
                ++counts[11];
                counts[12] += 9 - t;
            }
        }
        if (cut) cut->see(a.pre[9], pred[9], bits(pred[9]) ^ bits(a.pre[9]), 9);
        if (cut) {
            int scan = 6 * (10 - i) + 8 * cut->flips + (cut->t < 0 ? 0 : 40);
            work += scan;
            counts[17] += scan;
        }
        counts[13] += 10 - j;
        return w.read(pred[9].relu());
    }
};

struct Rays {
    double d[K + 1], sv[K + 1], threshold;
};
static_assert(sizeof(Rays) == 9 * sizeof(double));

// Intersect the nine winning half-lines, then map both ends back to survival.
inline double integral(const Logits &y, const Logits &z, int q, int a, int b, const Rays &r, bool tail,
                       double bend, double &extra, double v0 = 0., double v1 = 1.) {
    double lo = 0., hi = tail ? INFINITY : 1.;
    for (int i = 0; i < 10; i++)
        if (i != q) {
            double u = y.v[q] - y.v[i], v = z.v[q] - z.v[i];
            if (u == v) {
                if (u < 0 || (u == 0 && i < q)) return 0.;
            } else if (u < v)
                lo = max(lo, u / (u - v));
            else
                hi = min(hi, u / (u - v));
        }
    if (lo >= hi) return 0.;
    auto survival = [&](double x) {
        x = v0 + (v1 - v0) * x;
        if (x == 0) return r.sv[a];
        if (x == 1) return r.sv[b];
        double den = bend + (1. - bend) * x;
        return den > 0 && std::isfinite(x) ? std::exp(-3. * (r.d[a] + (r.d[b] - r.d[a]) * x / den)) : 0.;
    };
    double mass = survival(lo) - survival(hi);
    if (lo >= 1.) {
        extra = mass;
        return 0.;
    }
    return mass;
}

struct Repair {
    int idx;
    Cut cut;
    Logits y;
};
struct Trace {
    int p, q, f, k;
    bool win;
    Logits y;
    double prob; // probability through the current knot
    double fallback;
};
constexpr int SETUP = 2048;
constexpr int TIE =
    16 + 48 + 8 * 288 + 160 + 128;   // sign pair and 8 dense steps, readout, two tests & reduction
constexpr int READ = 32 + 160 + 156; // first shift & relu, all logits, roots/mass and dispatch
extern "C" double solve(const double *weight, const Face *faces, int n, const Rays *spec, int mode,
                        int budget, int unit, int *counts, double *forecast) {
    Model w(weight);
    std::vector<Anchor> anchors(n);
    std::vector<Trace> traces(2 * n);
    std::vector<Repair> queue[3];
    bool legacy = mode == LEGACY;
    if (mode == PRIMARY || legacy)
        for (auto &list : queue)
            list.reserve(n / 2);
    int cost = SETUP + (TIE + unit) * n;
    if (cost > budget) return NAN;
    for (int j = 0; j < n; j++) {
        const Face &f = faces[j];
        auto &a = anchors[j];
        a.eval(w, f, legacy ? nullptr : &counts[19]);
        const auto &r = spec[int(f.upper)];
        double eps = r.threshold * a.y.spread();
        for (int flip = 0; flip < 2; flip++) {
            auto &t = traces[2 * j + flip];
            t.p = f.upper ? (flip ? f.a : f.b) : f.other;
            t.q = flip ? f.b : f.a;
            t.f = j;
            t.y = a.y;
            t.win = t.y.wins(t.q);
            t.prob = 0;
            t.fallback = t.win;
            t.k = 0;
            if (t.win) {
                counts[1]++;
                double limit = (!f.upper && t.p < t.q) ? eps * .5 : eps;
                if (mode == SECANT || t.y.lead(t.q) > limit)
                    t.k = -1;
                else
                    counts[2]++;
            }
        }
    }
    Impulse impulse;
    cost -= 16 * counts[19];
    bool sparse = mode <= SECANT || legacy;
    if (sparse) {
        counts[14] = impulse.init(w, faces, anchors.data(), n);
        cost += counts[14];
    }
    if (cost > budget) return NAN;
    // Give a weak leader its first check before projecting a loss out to the tail.
    for (int stage = 0; stage < 5; stage++) {
        int order = legacy && stage == 2 ? 3 : legacy && stage == 3 ? 2 : stage;
        int round = order == 2 || order == 4;
        int k = 1 + (order > 0) + (order > 2);
        for (auto &t : traces) {
            if (t.k < 0 || int(t.win) != round) continue;
            auto &f = faces[t.f];
            const auto &r = spec[int(f.upper)];

            int steps = 9 - min(t.p, t.q);
            int ops = steps * 288 + READ;
            if (cost + (sparse ? 15400 : ops) > budget) {
                counts[3 + int(t.win)]++;
                t.k = -1;
                continue;
            }
            Cut cut;
            bool inspect = (mode == PRIMARY || legacy) && t.k == 0;
            const Logits z = sparse ? impulse.move(w, f, anchors[t.f], t.p, t.q, k, ops, counts,
                                                   inspect ? &cut : nullptr)
                                    : anchors[t.f].move(w, f, t.p, t.q, k, mode == FROZEN);
            cost += ops;
            counts[4 + k]++;
            counts[8] += steps;
            if (t.win) counts[9]++;
            bool won = z.wins(t.q);
            bool ext = !won && k < K;
            double continuation = 0.;
            double bend = (t.k == k - 1 ? f.bend[k - 1] : 1.);
            if (inspect && won && cut.t >= 0 && cut.beta > 0 && cut.beta < 1) {
                int rank = t.win ? 2 : (f.upper ? 0 : 1);
                queue[rank].push_back({int(&t - traces.data()), cut, z});
                counts[18]++;
            }
            t.prob += integral(t.y, z, t.q, t.k, k, r, ext, bend, continuation);
            t.fallback = t.prob + (won ? r.sv[k] : continuation);
            if (won || k == K)
                t.k = -1;
            else {
                t.k = k;
                t.y = z;
            }
        }
    }
    // Spend only the remainder on kinks in the first interval of accepted wins.
    for (auto &list : queue) {
        for (const auto &job : list) {
            auto &t = traces[job.idx];
            const auto &f = faces[t.f];
            auto &a = anchors[t.f];
            auto &cut = job.cut;
            const auto &r = spec[int(f.upper)];
            int k = t.win ? 2 : 1;
            int work = (9 - cut.t) * 288 + 160 + 80 + 320;
            if (cost + work > budget) continue;
            Logits h = cut.evaluate(w, f, t.p, t.q, k);
            double bend = k == 1 ? f.bend[0] : 1.;
            double tmp = 0.;
            double before = integral(a.y, h, t.q, 0, k, r, false, bend, tmp, 0., cut.beta);
            double after = integral(h, job.y, t.q, 0, k, r, false, bend, tmp, cut.beta, 1.);
            t.fallback = before + after + r.sv[k];
            cost += work;
            counts[15] += work;
            counts[16]++;
        }
    }
    double ans = 0.;
    for (int i = 0; i < 2 * n; i++) {
        auto &t = traces[i];
        ans += t.fallback * faces[t.f].weight;
        if (forecast) forecast[i] = t.fallback;
    }
    counts[0] = cost;
    counts[10] = n;
    return .5 * ans;
}
