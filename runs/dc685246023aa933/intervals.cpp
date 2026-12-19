// Piecewise-affine propagation in physical X, through the full upper tail.
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr int D = 16, N = 10;

struct Line {
    const double *a, *r, *o, *x;
    int t, limit, count;
    double *out;
    const double *other, *sign;

    void add(double l, double h) {
        if (l >= h || count > limit) return;
        if (count && l <= out[count*2-1]) {
            out[count*2-1] = h;
            return;
        }
        if (++count <= limit) {
            out[2*count-2] = l;
            out[2*count-1] = h;
        }
    }

    void clip(const double *b, const double *v, double l, double h) {
        for (int k = 0; k < N; ++k) if (k != t) {
            double p = 0., q = 0.;
            for (int j = 0; j < D; ++j) {
                double m = o[t*D+j] - o[k*D+j];
                p += m*b[j];
                q += m*v[j];
            }
            if (q > 0.) l = std::max(l, -p/q);
            if (q < 0.) h = std::min(h, -p/q);
            if (q == 0. && (p < 0. || (p == 0. && k < t))) return;
            if (h <= l) return;
        }
        add(l, h);
    }

    void step(int s, const double *b, const double *v, double lo, double hi) {
        bool split = s == t && other;
        double cuts[2*D+1];
        int n = 0;
        for (int k = 0; k <= split; ++k) {
            const double *p = k ? other : b;
            for (int j = 0; j < D; ++j) if (v[j]) {
                double c = -p[j]/v[j];
                if (c > lo && c < hi) cuts[n++] = c;
            }
        }
        std::sort(cuts, cuts+n);
        cuts[n] = hi;
        for (int u = 0; u <= n; ++u) {
            double end = cuts[u];
            if (end <= lo) continue;
            double z = std::isfinite(end) ? (lo+end)*.5 : lo + 1. + std::abs(lo);
            double B[2][D], V[2][D];
            for (int k = 0; k <= split; ++k) {
                const double *p = k ? other : b;
                for (int j = 0; j < D; ++j) {
                    bool on = p[j]+v[j]*z > 0.;
                    B[k][j] = on ? p[j] : 0.;
                    V[k][j] = on ? v[j] : 0.;
                }
            }
            if (s == N-1) {
                clip(B[0], V[0], lo, end);
            } else {
                double C[D], W[D];
                for (int j = 0; j < D; ++j) {
                    double p = a[j]*x[s+1], q = 0.;
                    int side = split && sign[j] < 0.;
                    for (int k = 0; k < D; ++k) {
                        p += r[j*D+k]*B[side][k];
                        q += r[j*D+k]*V[side][k];
                    }
                    C[j] = p;
                    W[j] = q;
                }
                step(s+1, C, W, lo, end);
            }
            lo = end;
        }
    }
};
}

extern "C" int intervals(int n, int limit, const double *w, const double *x,
                         const int *t, const double *u, const double *drive,
                         int split, const double *other, const double *sign, double *out) {
    int maximum = 0;
    for (int i = 0; i < n; ++i) {
        Line f{w, w+D, w+D+D*D, x+N*i, t[i], limit, 0, out+2*limit*i,
               split ? other+D*i : nullptr, sign+D*i};
        f.step(t[i], drive+D*i, w, u[i], std::numeric_limits<double>::infinity());
        maximum = std::max(maximum, f.count);
    }
    return maximum;
}
