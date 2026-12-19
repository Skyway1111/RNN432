// Placement and Gaussian weights for the latest of the three leaders.
#include "quadrature.h"
#include <numeric>
#include <vector>

namespace {
double fourth(double u) {
    // Three Halley steps on the shorter tail of the Beta(7,4) CDF.
    constexpr double cut = 176. / 1024;
    bool low = u < cut;
    double p = low ? u : 1. - u, k = low ? 7. : 4.;
    double s = std::exp(std::log(p / (low ? 120. : 210.)) / k);
    double end = low ? std::pow(cut / 120., 1. / 7.) : std::pow((1. - cut) / 210., .25);
    double a = (10. - k) / (k + 1.), b = (.5 - end - a * end * end) / (end * end * end);
    double t = s * (1. + s * (a + s * b));
    for (int iter = 0; iter < 3; iter++) {
        double q = 1. - t, t3 = t * t * t, q3 = q * q * q;
        double f = low ? t * t3 * t3 * (1. + q * (7. + q * (28. + 84. * q)))
                       : t * t3 * (1. + q * (4. + q * (10. + q * (20. + q * (35. + q * (56. + 84. * q))))));
        double denom = 840. * t3 * q3 * (low ? t3 : q3);
        double h = (f - p) / denom;
        t -= h / (1. - .5 * h * ((k - 1.) / t - (10. - k) / q));
    }
    return low ? t : 1. - t;
}
// Alternate half of the costly early triples in each block.
void roles(int n, int *idx) {
    int j = 0;
    for (int h = 0; h < n; h++) {
        for (int a = 0; a < 10; a++)
            for (int b = a + 1; b < 10; b++)
                for (int k = b + 1; k < 10; k++) {
                    bool half = k < 5 ? (((a + 1) % 5 == b || (a + 1) % 5 == k) +
                                             ((b + 1) % 5 == a || (b + 1) % 5 == k) +
                                             ((k + 1) % 5 == a || (k + 1) % 5 == b) ==
                                         1)
                                      : (b - a == 1 || b - a == 4);
                    if (k < 6 && half != bool(h % 2))
                        continue;
                    bool sign = (b - a) * 2 < k || ((b - a) * 2 == k && a % 2 == 0);
                    sign ^= (h / (k > 5 ? 1 : 2)) & 1;
                    idx[3 * j] = sign ? a : b;
                    idx[3 * j + 1] = sign ? b : a;
                    idx[3 * j + 2] = k;
                    j++;
                }
    }
}
// Full Cartesian coverage of the first D,Z,F bits within each fixed placement.
void rule(Order &rng, int count, int height, int stride, const int *positions, double *u, int rows) {
    int depth = __builtin_ctz(height);
    int width[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    constexpr int order[] = {1, 2, 1, 0, 2, 0, 1, 2};
    for (int j = 0; j < depth; j++)
        width[order[j]] *= 2;
    int n = height * count;
    std::vector<int> loc(n), tmp(std::max(count, height)), cells(n);
    for (int c = 0; c < count; c++) {
        for (int i = 0; i < height; i++)
            loc[c * height + i] = positions[c] + i * stride;
        rng.permute(loc.data() + c * height, height);
    }
    int step = 1;
    for (int k = 0; k < 10; k++) {
        int w = width[k], fine = height / w;
        for (int c = 0; c < count; c++) {
            for (int a = 0; a < w; a++) {
                int offset = c * height;
                for (int j = 0; j < fine; j++) {
                    int t = j % step + (j / step * w + a) * step;
                    tmp[j] = loc[offset + t];
                }
                rng.permute(tmp.data(), fine);
                for (int j = 0; j < fine; j++)
                    cells[(a * fine + j) * count + c] = tmp[j];
            }
        }
        for (int j = 0; j < height; j++) {
            int *set = cells.data() + j * count;
            rng.permute(set, count);
            for (int p = 0; p < count; p++) {
                double jitter = (uint32_t(rng.next()) + .5) * 0x1p-32;
                u[set[p]] = (j * count + p + jitter) / n;
            }
        }
        u += rows;
        step *= w;
    }
}
} // namespace
extern "C" void layout(int n, uint64_t seed, float *rows) {
    constexpr double high = 4.5;
    const double upper = 1. - .5 * std::erfc(high / std::sqrt(2.));
    int m = 110 * n;
    std::vector<int> idx(3 * m), perm(m);
    std::vector<double> u(10 * m), w(m);
    roles(n, idx.data());
    Order rng{seed};
    for (int early = 1; early >= 0; early--) {
        int period = early ? 4 : 2, span = early ? 10 : 100, count = std::min(period, n) * span;
        std::vector<int> pos(count);
        int h = 0;
        for (int t = 0; t < std::min(period, n); t++) {
            for (int j = 0; j < span; j++)
                pos[h++] = 110 * t + j + (early ? 0 : 10);
        }
        rule(rng, count, std::max(1, n / period), 110 * period, pos.data(), u.data(), m);
    }

    std::iota(perm.begin(), perm.end(), 0);
    for (int i = 0; i < m; i += 110)
        rng.permute(perm.data() + i, 110);
    for (int t = 0; t < m; t++) {
        auto read = [&](int j) { return u[m * j + t]; };
        double f = fourth(read(0)), x = read(1), y = read(2);
        double root = std::sqrt(std::sqrt(x));
        double g = n < 4 ? 1. : root / std::sqrt(root) * root;
        double h = n < 4 ? 1. : std::sqrt(std::sqrt(std::sqrt(y)));
        double e = std::sqrt(1. - y * h), d = e * x * g;
        auto *r = rows + 21 * perm[t];
        auto *id = idx.data() + 3 * t;
        int a = id[0], b = id[1], k = id[2];
        r[a] = normal((f + (1. - f) * (1. - e + d)) * upper);
        r[b] = normal((f + (1. - f) * (1. - e)) * upper);
        r[k] = normal(f * upper);
        r[10] = a;
        r[11] = b;
        r[12] = k;
        r[13] = high;
        int rank = std::min(6, int(read(9) * 7)), j = 0;
        for (int l = 0; l < 10; l++)
            if (l != a && l != b && l != k) {
                r[l] = j == rank ? r[k] : normal(f * upper * read(3 + j - (j > rank)));
                j++;
            }
        r[14] = 1. / ((1. - f) * upper);
        r[18] = 1. - e;
        r[19] = d;
        r[20] = e - d;
        w[t] = h * g * (k < 6 ? 2. : 1.);
    }
    // Shrink pair frequencies toward uniform and give each label one tenth of the mass.
    double norm = std::accumulate(w.begin(), w.begin() + m, 0.);
    double pair[100] = {}, target[10] = {};
    auto fill = [&](int t, int g) {
        int *id = idx.data() + 3 * t;
        int goal = id[g == 0 ? 1 : g == 1 ? 2 : 0];
        return 10 * id[g < 2 ? 0 : 2] + goal;
    };
    for (int t = 0; t < m; t++)
        for (int j = 0; j < 3; j++) {
            float *r = rows + 21 * perm[t];
            pair[fill(t, j)] += w[t] * r[18 + j];
        }
    for (int t = 0; t < m; t++)
        for (int j = 0; j < 3; j++) {
            float *r = rows + 21 * perm[t];
            int ix = fill(t, j);
            double v = w[t] / (pair[ix] + norm * 2 / (90 * n));
            r[15 + j] = v;
            target[ix % 10] += v * r[18 + j];
        }
    for (int t = 0; t < m; t++)
        for (int j = 0; j < 3; j++) {
            float *r = rows + 21 * perm[t];
            r[15 + j] /= 10 * target[fill(t, j) % 10];
        }
}
