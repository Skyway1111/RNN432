// Timing includes packing the 432 weights and returning the scalar per network.
#include <chrono>
#include <cstdint>
#include <cstring>
using Clock = std::chrono::steady_clock;
using Rank = void (*)(int, double, const double *, const double *, const double *, const double *,
                      const int *, long, double *);
using Speed = int (*)(const void *, const void *, int, uint64_t *, int, int);
using Line = void (*)(const double *, int, const float *, int, const float *, int, int, int *, double *,
                      float *);
static inline uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}
extern "C" uint64_t t_speed(Speed calc, const double *w, const void *x, int n, uint64_t *seed, int f,
                            int k, int *out) {
    auto t = Clock::now();
    if (f) {
        float z[432];
        for (int i = 0; i < 432; i++)
            z[i] = w[i];
        *out = calc(z, x, n, seed, 1, k);
    } else
        *out = calc(w, x, n, seed, 0, k);
    return elapsed(t);
}
extern "C" uint64_t t_line(Line solve, const double *w, const float *tab, int m, const float *r, int cap,
                           double *out) {
    auto t = Clock::now();
    int count[12]{};
    solve(w, 1, tab, m, r, cap, 0, count, out, nullptr);
    return elapsed(t);
}
extern "C" uint64_t t_refine(Rank solve, const double *w, int m, double high, const double *x,
                             const int *id, const double *f, const double *sz, long budget, double *work,
                             double *out) {
    auto t = Clock::now();
    double r[256], o[160];
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++)
            r[16 * i + j] = w[16 + 16 * j + i];
        for (int j = 0; j < 10; j++)
            o[10 * i + j] = w[272 + 16 * j + i];
    }
    std::memset(work, 0, sizeof(double) * m * 8);
    solve(m, high, w, r, o, x, id, budget, work);
    double y = 0, z = 0;
    int i = 0;
    for (; i < m && work[8 * i + 3]; i++) {
        for (int j = 0; j < 3; j++) {
            y += f[3 * i + j] * work[8 * i + j];
            z += f[3 * i + j] * sz[3 * i + j];
        }
    }
    *out = (i == m) ? y : (i ? y / z : .1);
    return elapsed(t);
}
