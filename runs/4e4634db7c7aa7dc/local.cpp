#include "intervene.cpp"

// k=0,1 detach forecast-changing or other coordinate. k=2,3 equal-norm shams on other.
extern "C" void local(int t, int n, int target, const double *data,
                      double *state, double *errors, double *out) {
    for (int j=0; j<n; ++j, ++t, data+=2*batch) {
        const double lr = .04/std::sqrt(2.) * (t/16384.) * std::pow(.01, 2.*t/1048576.);
        const double rate = lr / (1.-std::pow(.9,t+1));
        const double scale = 1./std::sqrt(1.-std::pow(.999,t+1));
        for (int k=0; k<4; ++k) {
            double *w = state+k*3*weights, *m = w+weights, *v = m+weights;
            double g[weights], f[2];
            gradient(w, data, g);
            split(w, g, f);
            const int i = k == 0 ? target : 1-target;
            const double edit = k < 2 ? -f[i] : (k == 2 ? f[target] : -f[target]);
            const double before = g[i];
            g[i] += edit;
            errors[k] = std::max(errors[k], std::abs((g[i]-before)-edit));
            for (int l=0; l<weights; ++l) {
                w[l] = (1.-.001*lr)*w[l] - adam(g[l], m[l], v[l], rate, scale);
                *out++ = w[l];
            }
        }
    }
}
