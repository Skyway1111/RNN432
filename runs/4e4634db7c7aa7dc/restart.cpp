#include "intervene.cpp"

// Two zero-moment continuations with fresh bias correction but the original LR clock.
extern "C" void fresh(int step, int n, const double *data, double *state) {
    for (int j=0; j<n; ++j, ++step, data+=2*batch) {
        const double lr = .04/std::sqrt(2.) * (step/16384.) * std::pow(.01, 2.*step/1048576.);
        const double rate = lr / (1.-std::pow(.9,step+1-cut));
        const double scale = 1./std::sqrt(1.-std::pow(.999,step+1-cut));
        for (int arm=0; arm<2; ++arm) {
            double *w = state+arm*3*weights, *m = w+weights, *v = m+weights;
            double g[weights];
            gradient(w, data, g);
            for (int i=0; i<weights; ++i)
                w[i] = (1.-.001*lr)*w[i] - adam(g[i], m[i], v[i], rate, scale);
        }
    }
}
