// Pack one bit per (axis, bin). A qualifying pair has no equal bins.
#include <cstdint>
#include <vector>

extern "C" void product(int rows, int n, int m, const double *u, const double *y, double *out) {
    std::vector<uint64_t> lo(2*n), hi(2*n);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < 2*n; ++j, u += 10) {
            uint64_t a = 0, b = 0;
            for (int d = 0; d < 8; ++d) a |= 1ull << (8*d + int(m*u[d]));
            for (int d = 8; d < 10; ++d) b |= 1ull << (8*(d-8) + int(m*u[d]));
            lo[j] = a;
            hi[j] = b;
        }
        double sum = 0;
        for (int j = 0; j < n; ++j) {
            double z = 0;
            const auto a = lo[j], b = hi[j];
            #pragma omp simd reduction(+:z)
            for (int k = n; k < 2*n; ++k)
                z += ((lo[k] & a) | (hi[k] & b)) ? 0 : y[k];
            sum += y[j] * z;
        }
        out[r] = sum;
        y += 2*n;
    }
}
