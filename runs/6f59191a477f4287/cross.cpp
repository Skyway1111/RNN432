// A held trial never contributes to the choice or slope of its own control.
#include "points.cpp"
#include <cmath>

namespace {
inline double cdf(double z) { return .5 * std::erfc(-z * .7071067811865475244); }

double control(const double *trial, const double z[][10], const int *role, int i, int n,
               double f, double inv, double from) {
    int l = i==0 ? 1 : i==n-1 ? n-3 : i-1;
    int r = i==0 ? 2 : i==n-1 ? n-2 : i+1;
    int q = int(trial[3*i+1]);
    double xl = trial[3*l], step = trial[3*r]-xl;
    double lo = -INFINITY, hi = INFINITY;
    for (int a=0; a<3; a++) {
        int p = role[a];
        if (p==q) continue;
        double c = z[l][q]-z[l][p];
        double d = z[r][q]-z[r][p]-c;
        if (d>0) lo = std::max(lo, xl-step*(c/d));
        else if (d<0) hi = std::min(hi, xl-step*(c/d));
        else if (c<0 || (c==0 && p<q)) return 0.;
    }
    if (hi<=lo) return 0.;
    double weight = trial[3*i+2], x = trial[3*i];
    double a = std::max(from, (cdf(lo)-f)*inv);
    double b = std::min(from+weight, (cdf(hi)-f)*inv);
    return std::max(0.,b-a) - (lo<x && x<hi ? weight : 0.);
}
} // namespace

extern "C" void cross(const double *w, int rows, const double *x, const int32_t *spec,
                      const int32_t *role, const double *trial, int64_t limit, double *result) {
    const Net net(w);
    const double top = cdf(5.5);
    for (int row=0; row<rows; row++,x+=10,spec+=2,role+=3,result+=3) {
        auto left = limit;
        const int n = spec[0], k=spec[1];
        if ((left -= 17) < 0) return;
        double h[2][16], scores[12][10], suffix[2][16];
        int choice[12];
        for (int j=0; j<16; j++) h[1][j] = x[0]*net.first[x[0]>0][j];
        for (int t=1; t<k; t++)
            if (!net.step(h[t&1], x[t], net.rec, h[(t+1)&1], left, false)) return;
        double correct = 0.;
        for (int i=0; i<n; i++) {
            const double *prev = h[k&1];
            for (int t=k; t<9; t++) {
                if (!net.step(prev, t==k ? trial[3*i] : x[t], net.rec, suffix[t&1], left, false)) return;
                prev = suffix[t&1];
            }
            if (!net.step(prev, k==9 ? trial[3*i] : x[9], net.out, scores[i], left, false)) return;
            if ((left -= 12) < 0) return;
            choice[i] = std::max_element(scores[i],scores[i]+10)-scores[i];
            if (choice[i] == int(trial[3*i+1])) correct += trial[3*i+2];
        }
        if ((left -= 16) < 0) return;
        double f = cdf(x[k]), inv = 1./(top-f), start = 0., delta = 0.;
        for (int i=0; i<n; i++) {
            if ((left -= 6) < 0) return;
            if (i==0 || i==n-1 || choice[i-1]!=choice[i+1]) {
                if ((left -= 60) < 0) return;
                delta += control(trial, scores, role, i, n, f, inv, start);
            }
            start += trial[3*i+2];
        }
        trial += 3*n;
        result[0] = correct;
        result[1] = limit-left;
        result[2] = delta;
        limit = left;
    }
}
