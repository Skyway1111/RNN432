#include "tiny.cpp"

struct State {
    double w[10], m[10], v[10];
};

// P is the direction in a recurrent column that moves both normalized gate roots apart.
static inline void change(const double *w, const double *base, double *g, double delta, bool reflected) {
    const double a = std::abs(w[9] - w[7]), b = std::abs(w[8] - w[6]);
    if (a * a + b * b == 0.)
        return;
    for (int i = 2; i <= 3; ++i) {
        const double x = base[i], y = base[i + 2], z = (a * x + b * y) / (a * a + b * b);
        const double h = reflected && x * x + y * y > 0 ? -4 * z * z * (a * a + b * b) / (x * x + y * y) : 0.;
        g[i] += h * x + delta * z * a;
        g[i + 2] += h * y + delta * z * b;
    }
}

extern "C" void step(int step, int steps, int arms, const double *x, State *s, const int *mode,
                     const int *limit, const double *threshold, double *out) {
    const bool split = std::any_of(mode, mode + arms, [](int k) { return k >= 9; });
    for (int j = 0; j < steps; ++j, ++step, x += 2048) {
        const double lr = .04 / std::sqrt(2.) * std::min(step / 16384., 1.) *
                          std::max(std::pow(.01, 2. * step / 1048576.), .01);
        const double rate = lr / (1. - std::pow(.9, step + 1));
        const double scale = 1. / std::sqrt(1. - std::pow(.999, step + 1));
        alignas(64) double sets[3][2048] = {};
        if (split) {
            int c[3] = {};
            for (int k = 0; k < batch; ++k) {
                const double a = x[k], b = x[k + batch];
                const bool sel[] = {a * a + b * b <= threshold[0], std::abs(a - b) <= threshold[1],
                                    k < limit[j]};
                for (int i = 0; i < 3; i++)
                    if (sel[i]) {
                        sets[i][c[i]] = a;
                        sets[i][batch + c[i]++] = b;
                    }
            }
        }
        for (int h = 0; h < arms; ++h) {
            auto &a = s[h];
            const int k = mode[h];
            double g[10], z[10], u[10];
            gradient(a.w, x, g, true, true);
            std::copy_n(g, 10, z);
            if (k >= 1 && k <= 5)
                change(a.w, g, z, k == 2 ? -2. : k == 3 ? 1. : -1., false);
            if (k == 8)
                change(a.w, g, z, 2., true);
            if (k >= 9 && k <= 11) {
                double local[10];
                gradient(a.w, sets[k - 9], local, true, true);
                change(a.w, local, z, -1., false);
            }
            for (int i = 0; i < 10; i++) {
                double m = k == 5 ? g[i] : z[i], v = k == 4 ? g[i] : z[i];
                a.m[i] = .9 * a.m[i] + .1 * m;
                a.v[i] = .999 * a.v[i] + .001 * v * v;
                u[i] = rate * a.m[i] / (scale * std::sqrt(a.v[i]) + 1.e-8);
            }
            if (k == 6 || k == 7)
                change(a.w, u, u, k == 6 ? -1. : -2., false);
            for (int i = 0; i < 10; i++)
                *out++ = a.w[i] = (1. - .001 * lr) * a.w[i] - u[i];
        }
    }
}
