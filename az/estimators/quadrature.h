#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
// Fisher-Yates permutations using SplitMix64.
struct Order {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    template <class It> void permute(It start, int n) {
        for (int i = n - 1; i > 0; i--)
            std::swap(start[i], start[((next() >> 32) * (i + 1)) >> 32]);
    }
};
// P. Acklam's inverse Gaussian rational coefficients.
inline double normal(double p) {
    if (p < .02425 || p > .97575) {
        double u = std::sqrt(-2. * std::log(std::min(p, 1 - p)));
        double a = (((((-.007784894002430293 * u - .3223964580411365) * u - 2.400758277161838) * u -
                      2.549732539343734) *
                         u +
                     4.374664141464968) *
                        u +
                    2.938163982698783);
        double b = ((((.007784695709041462 * u + .3224671290700398) * u + 2.445134137142996) * u +
                     3.754408661907416) *
                        u +
                    1.);
        return p < .5 ? a / b : -a / b;
    }
    double x = p - .5, u = x * x;
    double a =
        (((((-39.69683028665376 * u + 220.9460984245205) * u - 275.9285104469687) * u + 138.3577518672690) *
              u -
          30.66479806614716) *
             u +
         2.506628277459239);
    double b =
        (((((-54.47609879822406 * u + 161.5858368580409) * u - 155.6989798598866) * u + 66.80131188771972) *
              u -
          13.28068155288572) *
             u +
         1.);
    return x * a / b;
}
} // namespace
