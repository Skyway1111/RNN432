// Measure native entry to return on one thread. Function pointers allow both solver builds
// and the pinned parent to use identical call boundaries without Python dispatch overhead.
#include <chrono>
#include <cstdint>
#include <cstring>

using Clock = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;
using Solve = void (*)(const double *, int, const void *, const void *, int, int, int, int *, double *,
                       float *);
using Place = void (*)(int, unsigned, const void *, void *, int, double *, int *);
using IID = void (*)(const double *, int, int, void *, uint64_t, int, int, int *, int *);
using Old = double (*)(const double *, const void *, int, const void *, int, int, int, int *, double *);

extern "C" uint64_t t_flow(Solve solve, Place place, unsigned seed, const double *w, int len, void *f,
                           const void *r, int n, int cap, int mode, int *counts, double *out) {
    auto start = Clock::now();
    if (place)
        place(n / 45, seed, r, f, 1, nullptr, nullptr);
    std::memset(counts, 0, len * 10 * sizeof(int));
    solve(w, len, f, r, n, cap, mode, counts, out, nullptr);
    return std::chrono::duration_cast<ns>(Clock::now() - start).count();
}
extern "C" uint64_t t_iid(IID iid, const double *w, int len, int n, void *x, uint64_t seed, int bits,
                          int generated, int *hits) {
    auto start = Clock::now();
    iid(w, len, n, x, seed, bits, generated, nullptr, hits);
    return std::chrono::duration_cast<ns>(Clock::now() - start).count();
}
extern "C" uint64_t t_parent(Old old, const double *w, int len, void *f, int n, const void *r, int cap,
                             int *counts, double *out) {
    auto start = Clock::now();
    std::memset(counts, 0, len * 20 * sizeof(int));
    for (int j = 0; j < len; ++j)
        out[j] = old(w + 432 * j, f, n, r, 1, cap, 850, counts + 20 * j, nullptr);
    return std::chrono::duration_cast<ns>(Clock::now() - start).count();
}
