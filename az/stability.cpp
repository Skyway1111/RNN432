#include "centers.cpp"

// Project a proposed update onto the chosen boundary eigenvector in Adam's metric.
static inline void attenuate(double *dw, const double (*J)[10], const double *d, int which) {
    double a = 0, b = 0, c = 0;
    for (int i = 0; i < 10; i++) {
        a += J[0][i] * J[0][i] * d[i];
        b += J[0][i] * J[1][i] * d[i];
        c += J[1][i] * J[1][i] * d[i];
    }
    double t = .5 * std::atan2(2 * b, a - c);
    double u = std::cos(t), v = std::sin(t);
    if (which == 2) {
        double h = u;
        u = -v;
        v = h;
    }
    double z[10], den = 0, g = 0;
    for (int i = 0; i < 10; i++) {
        z[i] = J[0][i] * u + J[1][i] * v;
        g += z[i] * dw[i];
        den += d[i] * z[i] * z[i];
    }
    double n = 0, p = 0, fac = .4 * g / den;
    for (int i = 0; i < 10; i++) {
        double projected = dw[i] - fac * d[i] * z[i];
        n += dw[i] * dw[i];
        p += projected * projected;
        if (which != 3)
            dw[i] = projected;
    }
    if (which == 3 && n > 0)
        for (int i = 0; i < 10; i++)
            dw[i] *= std::sqrt(p / n);
}
extern "C" void turn(int step, int steps, int arms, const double *x, State *cases, const double *design,
                     const double *rule, const double *vf, State *path, int *bad) {
    for (int t = 0; t < steps; t++, step++, x += 2048) {
        const double rate = .04 / std::sqrt(2.) * std::min(step / 16384., 1.) *
                            std::max(std::pow(.01, 2. * step / 1048576.), .01);
        const double c2 = 1. / std::sqrt(1. - std::pow(.999, step + 1));
        for (int j = 0; j < arms; ++j) {
            const auto o = design + 9 * j;
            auto &s = cases[j];
            const double beta = o[7], lr = rate * o[6];
            double g[10], d[10], stepdir[10], J[2][10], r[2];
            gradient(s.w, x, g, true, true);
            bool ok = true;
            if (o[0] == 0) {
                ok = residual(s.w, x, rule, J, r);
                if (!ok)
                    bad[j]++;
                else
                    for (int k = 0; k < 2; k++)
                        for (int i = 0; i < 10; i++)
                            g[i] -= r[k] * J[k][i];
            }
            for (int i = 0; i < 10; i++) {
                s.m[i] = beta * s.m[i] + (beta == .9 ? .1 : 1. - beta) * g[i];
                s.v[i] = .999 * s.v[i] + .001 * g[i] * g[i];
                double denom = o[5] ? vf[10 * j + i] : c2 * std::sqrt(s.v[i]);
                d[i] = 1. / (denom + 1e-8);
                stepdir[i] = -.001 * s.w[i] - d[i] * s.m[i];
            }
            // At age 8192 the correction 1-beta1^t rounds to 1 at all beta1 used here.
            if (o[8] != 0 && ok)
                attenuate(stepdir, J, d, int(o[8]));
            for (int i = 0; i < 10; i++)
                s.w[i] += lr * stepdir[i];
            *path++ = s;
        }
    }
}
