#include "tiny.cpp"

struct State {
    double w[10], m[10], v[10];
};
struct Option {
    double m[2], v[2], n, freeze, rate;
};
// Gaussian expectation of the virtual linear classifier, integrated by parts.
static inline double expected(double S, double c, double s, const double *rule) {
    const double norm = std::sqrt(1. + c * c), L = S * norm;
    double b = 0.;
    for (int i = 0; i < 32; ++i)
        b += rule[32 + i] * std::exp(-rule[i] / (L * L));
    return S / (2. * std::sqrt(2. * M_PI)) * (c / norm * (1. - b / (L * L)) - s / std::sqrt(2.));
}
// Return dc/dw and the two empirical gradients minus their expectations.
static inline bool residual(const double *w, const double *x, const double *rule, double fn[2][10],
                            double mean[2]) {
    const double d[] = {w[8] - w[6], w[9] - w[7]};
    const double S = -d[0] * w[0] - d[1] * w[1];
    if (w[0] * w[1] >= 0. || w[0] * d[0] >= 0. || w[1] * d[1] >= 0. || S < 1.)
        return false;
    double c[2];
    for (int i = 0; i < 2; ++i) {
        int col = (w[0] > 0 ? i : 1 - i);
        const double a = std::abs(w[col]);
        c[i] = a * (w[2 + col] * d[0] + w[4 + col] * d[1]) / S;
        mean[i] = expected(S, c[i], i ? -1. : 1., rule);
        auto P = fn[i];
        std::fill_n(P, 10, 0.);
        for (int k = 0; k < 2; ++k) {
            P[k] = c[i] * d[k] / S;
            P[2 + 2 * k + col] = a * d[k] / S;
            P[8 + k] = (a * w[2 + 2 * k + col] + w[k] * c[i]) / S;
            P[6 + k] = -P[8 + k];
        }
        P[col] += c[i] / w[col];
    }
    double g = 0., h = 0.;
#pragma omp simd reduction(+ : g, h)
    for (int k = 0; k < batch; ++k) {
        const double v = x[k], y = x[k + batch], u = std::abs(v);
        const double z = S * ((v > 0 ? c[0] : c[1]) * u - y);
        const double t = y < v ? -1. : 1.;
        const double e = std::exp(-std::abs(z));
        const double r = t * u * (t * z > 0 ? 1. : e) / (1. + e);
        g += v > 0 ? r : 0.;
        h += v < 0 ? r : 0.;
    }
    mean[0] = S * g / batch - mean[0];
    mean[1] = S * h / batch - mean[1];
    return true;
}
extern "C" void run(int step, int steps, int arms, int packs, const double *x, State *cases, const Option *opt,
                    const double *rule, const double *vf, double *obs, int *bad) {
    for (int t = 0; t < steps; ++t, ++step, x += packs * 2048) {
        const double rate = .04 / std::sqrt(2.) * std::min(step / 16384., 1.) *
                            std::max(std::pow(.01, 2. * step / 1048576.), .01);
        const double c1 = 1. / (1. - std::pow(.9, step + 1)),
                     c2 = 1. / std::sqrt(1. - std::pow(.999, step + 1));
        alignas(64) double quarter[2048];
        for (int i = 0; i < 2048; ++i)
            quarter[i] = x[i % 256 + (i / 1024) * 1024];
        for (int j = 0; j < arms; ++j) {
            const auto &f = opt[j];
            auto &a = cases[j];
            double lr = rate * f.rate;
            double g[10], gm[10], gv[10];
            gradient(a.w, f.n == 256 ? quarter : x, g, true, true);
            if (f.n == 4096) {
                for (int k = 1; k <= 3; ++k) {
                    double u[10];
                    gradient(a.w, x + 2048 * k, u, true, true);
                    for (int i = 0; i < 10; ++i)
                        g[i] += u[i];
                }
                for (double &v : g)
                    v *= .25;
            }
            std::copy_n(g, 10, gm);
            std::copy_n(g, 10, gv);
            if (f.m[0] != 1. || f.m[1] != 1. || f.v[0] != 1. || f.v[1] != 1.) {
                double J[2][10], r[2];
                if (!residual(a.w, x, rule, J, r))
                    bad[j]++;
                else
                    for (int col = 0; col < 2; ++col)
                        for (int i = 0; i < 10; ++i) {
                            double v = r[col] * J[col][i];
                            gm[i] += (f.m[col] - 1.) * v;
                            gv[i] += (f.v[col] - 1.) * v;
                        }
            }
            for (int i = 0; i < 10; ++i) {
                a.m[i] = .9 * a.m[i] + .1 * gm[i];
                a.v[i] = .999 * a.v[i] + .001 * gv[i] * gv[i];
                double denom = f.freeze ? vf[10 * j + i] : c2 * std::sqrt(a.v[i]);
                a.w[i] = (1. - .001 * lr) * a.w[i] - lr * c1 * a.m[i] / (denom + 1.e-8);
                *obs++ = a.w[i];
            }
        }
    }
}
