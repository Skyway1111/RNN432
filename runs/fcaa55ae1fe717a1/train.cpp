// Gradient and AdamW from tiny-basins (1c25ac7). Add coordinate rates and quadrant forks.
#include <algorithm>
#include <cassert>
#include <cmath>

// Two bias-free ReLU steps. Flat weights are Wi, Wh (row-major), Wo (row-major).
constexpr int batch = 1024, weights = 10;

extern "C" void gradient(const double *w, const double *x, double *g) {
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
        a0 += b0*v + (h0>0 ? (b0*w[2] + b1*w[4])*u : 0.);
        a1 += b1*v + (h1>0 ? (b0*w[3] + b1*w[5])*u : 0.);
    }
    double sum[] = {a0,a1,r00,r01,r10,r11,-o0,-o1,o0,o1};
    for (int i=0; i<weights; ++i) g[i] = sum[i]/batch;
}

// Zero inputs give zero gradient. Remove Q or the first |Q| other examples,
// preserving the batch divisor. Only one gradient component will use this data.
extern "C" void masked(const double *x, int p, double *omit_q, double *omit_other) {
    int n = 0;
    for (int k=0; k<batch; ++k)
        n += p*x[k]<0 && p*x[batch+k]<0;
    assert(n <= batch/2);
    for (int k=0; k<batch; ++k) {
        bool q = p*x[k]<0 && p*x[batch+k]<0;
        bool other = !q && n>0;
        n -= other;
        for (int i : {k, batch+k}) {
            omit_q[i] = q ? 0. : x[i];
            omit_other[i] = other ? 0. : x[i];
        }
    }
}

// State[arm, weight/moment1/moment2, parameter]. H is the parameter scale.
extern "C" void train(int step, int steps, int arms, const double *data,
                      double *state, double *out, const double *H, int edit, int p) {
    double subset[2][2*batch];
    for (int j=0; j<steps; ++j, ++step, data+=2*batch) {
        const double lr = .04/std::sqrt(2.) * std::min(step/16384., 1.)
                        * std::max(std::pow(.01, 2.*step/1048576.), .01);
        const double rate = lr / (1.-std::pow(.9,step+1));
        const double scale = 1./std::sqrt(1.-std::pow(.999,step+1));
        if (edit >= 0) masked(data, p, subset[0], subset[1]);
        for (int arm=0; arm<arms; ++arm) {
            double *w = state+arm*3*weights, *m = w+weights, *v = m+weights;
            double g[weights];
            gradient(w, data, g);
            if (edit >= 0 && arm) {
                double cut[weights];
                gradient(w, subset[arm-1], cut);
                g[edit] = cut[edit];
            }
            for (int i=0; i<weights; ++i) {
                const double h = H[arm*weights+i];
                m[i] = .9*m[i]+.1*g[i];
                v[i] = .999*v[i]+.001*g[i]*g[i];
                w[i] = (1.-.001*lr)*w[i] - (rate/h)*m[i]/(scale*std::sqrt(v[i])+1e-8*h);
                *out++ = w[i];
            }
        }
    }
}

// E follow-up, 4 arms: direction B/S, length B/S. Form both displacements
// on the same moments, then change only direction or only length of this group.
extern "C" void project(int step, int steps, int j, const double *data,
                        double *state, double *out, const double *H) {
    double one[4*weights];
    std::fill_n(one, 4*weights, 1.);
    for (int n=0; n<steps; ++n, ++step, data+=2*batch, out+=4*weights) {
        train(step, 1, 4, data, state, out, one, -1, 0);
        const double rate = .04/std::sqrt(2.)*(step/16384.)*std::pow(.01, 2.*step/1048576.)
                            / (1.-std::pow(.9,step+1));
        const double scale = 1./std::sqrt(1.-std::pow(.999,step+1));
        for (int arm=0; arm<4; ++arm) {
            double *w = state+arm*3*weights, *m = w+weights, *v = m+weights;
            double uu=0., vv=0., u[weights], y[weights];
            for (int i : {j, j+6, j+8}) {
                const double h = H[arm*weights+i], den = scale*std::sqrt(v[i]);
                u[i] = m[i]/(den+1e-8);
                y[i] = m[i]/(den+1e-8*h)/h;
                uu += u[i]*u[i];
                vv += y[i]*y[i];
            }
            if (uu == 0. || vv == 0.) continue;
            const double ratio = std::sqrt(uu/vv);
            for (int i : {j, j+6, j+8}) {
                const double changed = arm<2 ? y[i]*ratio : u[i]/ratio;
                w[i] += rate*(u[i]-changed);
                out[arm*weights+i] = w[i];
            }
        }
    }
}
