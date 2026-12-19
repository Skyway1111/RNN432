// Best Gaussian step approximation. Work in probability coordinates u=Phi(z).
#include <algorithm>
#include <array>
#include <cmath>

constexpr int cap = 64;  // Python checks 2*k+2 <= cap
using Hist = std::array<double,10>;

extern "C" void fit_steps(int n, int k, int grid, int mode, const double *p, const int *y,
                         const int *target, double *loss, double *cuts, int *codes) {
    int stride = mode == 3 ? 4 : 3;
    for (int r = 0; r < n; ++r, p += k, y += k, target += 3, loss += 8, cuts += stride, codes += stride) {
        double b[cap] = {};
        int m = 1;
        for (int i = 0; i < k && p[i] < 1; ++i) {
            if (grid) {
                double g = grid < 0 ? 1-std::sqrt(1-p[i]) : p[i];
                double u = std::floor(g*std::abs(grid))/std::abs(grid);
                double v = std::ceil(g*std::abs(grid))/std::abs(grid);
                b[m++] = grid < 0 ? u*(2-u) : u;
                b[m++] = grid < 0 ? v*(2-v) : v;
            } else b[m++] = p[i];
        }
        b[m++] = 1;
        std::sort(b,b+m);
        m = std::unique(b,b+m)-b;
        Hist cdf[cap] = {};
        int h = 0;
        for (int i = 1; i < m; ++i) {
            cdf[i] = cdf[i-1];
            double lo = b[i-1];
            while (p[h] < b[i]) {
                cdf[i][y[h]] += p[h]-lo;
                lo = p[h++];
            }
            cdf[i][y[h]] += b[i]-lo;
        }
        double best[7][cap];
        int prev[7][cap], cls[7][cap];
        std::fill_n(best[0], m, -1.);
        best[0][0] = 0;
        for (int t = 1; t <= 6; ++t) std::fill_n(best[t], m, -1.);
        double task = 0, old = -1;
        for (int j = 0; j < m; ++j) {
            int last = 0;
            for (int c = 1; c < 9; ++c)
                if (cdf[m-1][c]-cdf[j][c] > cdf[m-1][last]-cdf[j][last]) last = c;
            double end = cdf[m-1][last]-cdf[j][last];
            for (int i = 0; i <= j; ++i) {
                double mid = cdf[j][9]-cdf[i][9];
                int first = std::max_element(cdf[i].begin(),cdf[i].begin()+9)-cdf[i].begin();
                if (cdf[i][first] + mid + end > old) {
                    old = cdf[i][first] + mid + end;
                    if (mode == 0) {
                        cuts[0] = b[i]; cuts[1] = b[j]; cuts[2] = 1.;
                        codes[0] = first; codes[1] = 9; codes[2] = last;
                    }
                }
                task = std::max(task, cdf[i][target[0]]+mid+(cdf[m-1][target[2]]-cdf[j][target[2]]));
                double score = -1;
                int label = 0;
                for (int c = 0; c < 10; ++c) {
                    double s = cdf[j][c]-cdf[i][c];
                    if (s > score) { score = s; label = c; }
                }
                for (int t = 1; t <= 6; ++t) {
                    double s = best[t-1][i]+score;
                    if (s > best[t][j]) {
                        best[t][j] = s;
                        prev[t][j] = i;
                        cls[t][j] = label;
                    }
                }
            }
        }
        for (int t = 1; t <= 6; ++t) loss[t-1] = std::max(0., 1-best[t][m-1]);
        loss[6] = std::max(0., 1-task);
        loss[7] = std::max(0., 1-old);
        int j = m-1;
        for (int t = mode ? stride : 0; t > 0; --t) {
            cuts[t-1] = b[j];
            codes[t-1] = cls[t][j];
            j = prev[t][j];
        }
    }
}
