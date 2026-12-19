#include "edit.cc"

// Stratify by arrival at the last slot and by its rank among the leaders.
namespace {
constexpr double lambda[3] = {.0625, .25, 1.};
struct alignas(64) State {
    double value[16];
    inline void clear_negative() {
        for (double &v : value)
            v = std::max(0., v);
    }
    inline int best() const {
        int g = 0;
        for (int j = 1; j < 10; j++)
            if (value[j] > value[g])
                g = j;
        return g;
    }
};
struct Trial {
    State a, r[16], o[16];
    explicit Trial(const double *w) {
        for (int j = 0; j < 16; j++) {
            a.value[j] = w[j];
            for (int i = 0; i < 16; i++) {
                r[j].value[i] = w[16 + 16 * i + j];
                o[j].value[i] = i < 10 ? w[272 + 16 * i + j] : 0;
            }
        }
    }
    inline State project(const State *M, const State &h) const {
        __m512d B[2][2]{};
#pragma GCC unroll 16
        for (int i = 0; i < 16; i++) {
            auto y = _mm512_set1_pd(h.value[i]);
            B[i & 1][0] = _mm512_fmadd_pd(_mm512_load_pd(M[i].value), y, B[i & 1][0]);
            B[i & 1][1] = _mm512_fmadd_pd(_mm512_load_pd(M[i].value + 8), y, B[i & 1][1]);
        }
        State out;
        _mm512_store_pd(out.value, B[0][0] + B[1][0]);
        _mm512_store_pd(out.value + 8, B[0][1] + B[1][1]);
        return out;
    }
    inline State step(const State &h, double x) const {
        auto next = project(r, h);
        for (int j = 0; j < 16; j++)
            next.value[j] += a.value[j] * x;
        return next;
    }
    inline int hit(const State &h, int k, const double *x, int y) const {
        State z = h;
        for (int t = k + 1; t < 10; t++) {
            z = step(z, x[t]);
            z.clear_negative();
        }
        return project(o, z).best() == y;
    }
};
} // namespace

extern "C" void predict_doses(const double *w, const Cell *t, int m, const int *ids, const double *scale,
                              double *y) {
    Weights net(w);
    Chain in, out;
    in.reserve(64);
    out.reserve(64);
    for (int j = 0; j < m; j++) {
        const auto &row = t[j];
        Solver initial{net, row, {}, 1 << 24};
        auto f = initial.prefix<false>();
        double root = initial.u - f.z[ids[0]] / f.s[ids[0]];
        bool cross = initial.u < root && root < initial.h;
        double mass[7][3]{};
        for (int p = 0; p < 7; p++) {
            if (!cross && p) {
                std::copy_n(mass[0], 3, mass[p]);
                continue;
            }
            double d = p == 0 ? 0. : lambda[(p - 1) / 2];
            Policy site = p % 2 == 1 ? Policy{ids[0], ids[0], ids[0], d, d}
                                     : Policy{ids[0], ids[1], ids[2], d * scale[0], d * scale[1]};
            Solver s{net, row, {}, 1 << 24};
            edited(s, in, out, f, site, p == 0 ? 0 : 2);
            std::copy_n(s.mass, 3, mass[p]);
        }
        for (int b = 0; b < 3; b++)
            for (int p = 0; p < 7; p++)
                y[21 * (initial.k == 9) + 7 * b + p] += row.w[b] * mass[p][b] / row.norm;
    }
}

extern "C" void direct_doses(const double *w, const double *x, int n, const int *ids,
                             const double *scale, int *counts, int *detail) {
    Trial net(w);
    for (int row = 0; row < n; row++, x += 10) {
        int top[4] = {};
        for (int j = 1; j < 10; j++) {
            int s = std::min(4, j);
            while (s && x[top[s - 1]] < x[j]) {
                if (s < 4)
                    top[s] = top[s - 1];
                --s;
            }
            if (s < 4)
                top[s] = j;
        }
        const int k = std::max({top[0], top[1], top[2]});
        const int band = top[0] == k ? 2 : (top[1] == k ? 1 : 0);
        const int g = ids[0];
        State h{};
        for (int j = 0; j <= k; j++) {
            if (j > 0)
                h.clear_negative();
            h = net.step(h, x[j]);
        }
        const double level = x[k] - h.value[g] / w[g];
        h.clear_negative();
        int code = net.hit(h, k, x, top[1]);
        const double u = x[top[3]];
        if (x[top[0]] <= 4.5 && u < level && level < 4.5) {
            double delta = (x[k] - u) * (4.5 - level) * w[g] / (4.5 - u) - h.value[g];
            int last = k == 9;
            for (int j = 0; j < 3; j++) {
                State site = h, sham = h;
                site.value[g] += lambda[j] * delta;
                sham.value[ids[1 + last]] += lambda[j] * delta * scale[last];
                code |= net.hit(site, k, x, top[1]) << (2 * j + 1);
                code |= net.hit(sham, k, x, top[1]) << (2 * j + 2);
            }
        } else
            code *= 127;
        counts[(3 * (k == 9) + band) * 128 + code]++;
        if (detail)
            detail[row] = code;
    }
}
