#include <algorithm>
#include <cmath>

// Two bias-free ReLU steps. Flat weights are Wi, Wh (row-major), Wo (row-major).
constexpr int batch = 1024, weights = 10;

static void gradient(const double *w, const double *x, double *g, bool through0, bool through1) {
    const double d0 = w[8]-w[6], d1 = w[9]-w[7];
    double a0=0, a1=0, r00=0, r01=0, r10=0, r11=0, o0=0, o1=0;
    #pragma omp simd reduction(+:a0,a1,r00,r01,r10,r11,o0,o1)
    for (int k=0; k<batch; ++k) {
        const double u = x[k], v = x[batch+k];
        const double h0 = std::max(0., w[0]*u), h1 = std::max(0., w[1]*u);
        const double z0 = std::max(0., w[0]*v + w[2]*h0 + w[3]*h1);
        const double z1 = std::max(0., w[1]*v + w[4]*h0 + w[5]*h1);
        const double t = v<u ? -1. : 1.;
        const double margin = t*(d0*z0 + d1*z1);
        const double e = std::exp(-std::abs(margin));
        const double dl = t * (margin>0 ? 1. : e) / (1.+e);
        const double b0 = z0>0 ? dl*d0 : 0., b1 = z1>0 ? dl*d1 : 0.;
        o0 += dl*z0;
        o1 += dl*z1;
        r00 += b0*h0;
        r01 += b0*h1;
        r10 += b1*h0;
        r11 += b1*h1;
        a0 += b0*v + (through0 && h0>0 ? (b0*w[2] + b1*w[4])*u : 0.);
        a1 += b1*v + (through1 && h1>0 ? (b0*w[3] + b1*w[5])*u : 0.);
    }
    double sum[] = {a0,a1,r00,r01,r10,r11,-o0,-o1,o0,o1};
    for (int i=0; i<weights; ++i) g[i] = sum[i]/batch;
}

// state[arm, weight/moment1/moment2, parameter]. The first update has rate 0.
extern "C" void train(int step, int steps, int arms, const double *data,
                      double *state, double *out, const int *release) {
    for (int j=0; j<steps; ++j, ++step, data+=2*batch) {
        const double lr = .04/std::sqrt(2.) * std::min(step/16384., 1.)
                        * std::max(std::pow(.01, 2.*step/1048576.), .01);
        const double rate = lr / (1.-std::pow(.9,step+1));
        const double scale = 1./std::sqrt(1.-std::pow(.999,step+1));
        for (int arm=0; arm<arms; ++arm) {
            double *w = state+arm*3*weights, *m = w+weights, *v = m+weights;
            double g[weights];
            gradient(w, data, g, step >= release[2*arm], step >= release[2*arm+1]);
            for (int i=0; i<weights; ++i) {
                m[i] = .9*m[i]+.1*g[i];
                v[i] = .999*v[i]+.001*g[i]*g[i];
                w[i] = (1.-.001*lr)*w[i] - rate*m[i]/(scale*std::sqrt(v[i])+1e-8);
                *out++ = w[i];
            }
        }
    }
}
