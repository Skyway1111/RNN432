// Reuse the unchanged forward, fused gradient and ordinary training loop.
#include "../../az/tiny.cpp"

enum Arm { U, D, PLUS, LEFT, RIGHT, MIRROR, LENGTH, LATE };
constexpr int cut = 1536;
using Vec = double[2];

extern "C" void split(const double *w, const double *g, double *f) {
    // For sample x: a_j * d[h0 path]/da_j = sum_i R_ij * dL/dR_ij.
    for (int i=0; i<2; ++i)
        f[i] = w[i] != 0. ? (w[i+2]*g[i+2]+w[i+4]*g[i+4])/w[i] : 0.;
}

static inline double dot(const Vec &a, const Vec &b) {
    return a[0]*b[0]+a[1]*b[1];
}

static inline double length(double a, double b) {
    return std::sqrt(a*a+b*b);
}

static inline double adam(double g, double &m, double &v, double rate, double scale) {
    m = .9*m+.1*g;
    v = .999*v+.001*g*g;
    return rate*m/(scale*std::sqrt(v)+1e-8);
}

// During the intervention, track the other Wi moment history on the arm's own weights.
// extra: shadow m[2],v[2], cumulative lengths, max local matching errors.
extern "C" void branch(int step, int steps, int arms, const double *data,
                       double *state, double *extra, double *out) {
    for (int j=0; j<steps; ++j, ++step, data+=2*batch) {
        const double lr = .04/std::sqrt(2.) * (step/16384.) * std::pow(.01, 2.*step/1048576.);
        const double rate = lr / (1.-std::pow(.9,step+1));
        const double scale = 1./std::sqrt(1.-std::pow(.999,step+1));
        for (int k=0; k<arms; ++k) {
            double *w = state+k*3*weights, *m = w+weights, *v = m+weights, *e = extra+18*k;
            const int a = step < cut ? (k == LATE ? U : k) : (k == LATE ? D : U);
            if (a == U) {
                train(step, 1, 1, data, w, out);
                out += weights;
                continue;
            }
            double g[weights];
            gradient(w, data, g);
            Vec f, edit{}, u, d, take;
            split(w, g, f);
            if (a == PLUS || a == D) {
                const int sign = a == D ? -1 : 1;
                edit[0] = f[0]*sign;
                edit[1] = f[1]*sign;
            } else if (a == LEFT || a == RIGHT) {
                const int sign = a == LEFT ? 1 : -1;
                edit[0] = -f[1]*sign;
                edit[1] = f[0]*sign;
            }
            for (int i=0; i<2; ++i) {
                take[i] = adam(g[i]+edit[i], m[i], v[i], rate, scale);
                if (a == D) {
                    d[i] = take[i];
                    u[i] = adam(g[i], e[i], e[i+2], rate, scale);
                } else {
                    u[i] = a >= PLUS && a <= RIGHT ? adam(g[i], e[i+14], e[i+16], rate, scale) : take[i];
                    d[i] = adam(g[i]-f[i], e[i], e[i+2], rate, scale);
                }
            }
            if (a == MIRROR || a == LENGTH) {
                const double den = dot(u,u);
                const double coef = den == 0 ? 0 : (a == MIRROR ? 2*dot(u,d)/den
                                                                 : std::sqrt(dot(d,d)/den));
                for (int i=0; i<2; ++i)
                    take[i] = den == 0 ? d[i] : coef*u[i] - (a == MIRROR ? d[i] : 0.);
            }
            if (step < cut) {
                const double nf = std::sqrt(dot(f,f)), ne = std::sqrt(dot(edit,edit));
                const double dn = std::sqrt(dot(d,d)), tn = std::sqrt(dot(take,take));
                const double du = length(d[0]-u[0],d[1]-u[1]);
                const double tu = length(take[0]-u[0],take[1]-u[1]);
                e[4] += nf;
                e[5] += ne;
                e[6] += std::sqrt(dot(u,u));
                e[7] += dn;
                e[8] += tn;
                e[9] += du;
                e[10] += tu;
                e[11] = std::max(e[11], std::abs(nf-ne));
                e[12] = std::max(e[12], std::abs(dn-tn));
                e[13] = std::max(e[13], std::abs(du-tu));
            }
            for (int i=0; i<weights; ++i) {
                const double dx = i<2 ? take[i] : adam(g[i], m[i], v[i], rate, scale);
                w[i] = (1.-.001*lr)*w[i] - dx;
                *out++ = w[i];
            }
        }
    }
}
