#include <chrono>
extern "C" double narrow(const double *, const float *, int);
extern "C" double strata(const double *, const float *, int);
extern "C" long compact(const double *w, const float *small, const float *large, int blocks, double *y) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    *y = narrow(w,small,2)+strata(w,large,blocks);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
