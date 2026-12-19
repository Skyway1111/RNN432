// Float64 prefix-sharing control. A scalar matrix-column skip is a real skip here.
#include <algorithm>
#include <cstdint>

namespace {
struct Net {
    double a[16], rec[16][16], out[16][10], first[2][16]{};
    explicit Net(const double *w) {
        for (int p=0; p<16; p++) {
            a[p] = w[p];
            for (int j=0; j<16; j++) {
                rec[p][j] = w[16+16*j+p];
                first[a[p]>0][j] += a[p]*rec[p][j];
            }
            for (int j=0; j<10; j++)
                out[p][j] = w[272+16*j+p];
        }
    }

    template<int K>
    bool step(const double *prev, double x, const double (&m)[16][K], double *next,
              int64_t &left, bool dense) const {
        if ((left -= 32) < 0) return false;
        std::fill_n(next, K, 0.);
        for (int p=0; p<16; p++) {
            double z = prev[p] + x*a[p];
            if (dense || z>0) {
                if ((left -= K) < 0) return false;
                z = std::max(0., z);
                for (int j=0; j<K; j++) next[j] += z*m[p][j];
            }
        }
        return true;
    }
};
} // namespace

// Rows carry prefix, trial count and variable index. Triple for each point is value, label, mass.
extern "C" void points(const double *w, int rows, const double *x, const int32_t *spec,
                       const double *trial, int64_t limit, int dense, double *result) {
    const Net net(w);
    for (int r=0; r<rows; r++, x+=10, spec+=2, result+=2) {
        auto left = limit;
        const int count = spec[0], k = spec[1];
        if ((left -= 17) < 0) return;
        double h[2][16], scores[10];
        for (int j=0; j<16; j++) h[1][j] = x[0]*net.first[x[0]>0][j];
        for (int t=1; t<k; t++)
            if (!net.step(h[t&1], x[t], net.rec, h[(t+1)&1], left, dense)) return;
        double correct = 0;
        double suffix[2][16];
        for (int p=0; p<count; p++, trial+=3) {
            const double *prev = h[k&1];
            for (int t=k; t<9; t++) {
                if (!net.step(prev, t==k ? trial[0] : x[t], net.rec, suffix[t&1], left, dense)) return;
                prev = suffix[t&1];
            }
            if (!net.step(prev, k==9 ? trial[0] : x[9], net.out, scores, left, dense)) return;
            if ((left -= 12) < 0) return;
            if (std::max_element(scores, scores+10)-scores == int(trial[1])) correct += trial[2];
        }
        result[0] = correct;
        result[1] = limit-left;
        limit = left;
    }
}
