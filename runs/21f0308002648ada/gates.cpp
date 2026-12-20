#include <algorithm>
#include <array>
#include <cmath>

namespace {
using Vec = std::array<double,16>;

struct Sweep {
    const double *w,*x;
    int pos,y;
    double mu,lo,hi,mass;
    Vec initial;
    unsigned pattern[10]{};
    int mode;
    double *out;

    static double cdf(double t) {return .5*std::erfc(-t*.7071067811865475244);}

    void multiply(const double *r, double xt, const Vec& h, Vec& c, int n) {
        for (int j=0;j<n;++j) {
            double a = w[j]*xt;
            #pragma omp simd reduction(+:a)
            for (int i=0;i<16;++i) a += r[16*j+i]*h[i];
            c[j] = a;
        }
    }

    // Use the preactivations at the mean solely to define the fixed masks.
    void center() {
        Vec h{},v;
        for (int t=0;t<10;++t) {
            multiply(w+16,x[t],h,v,16);
            if (t==pos) initial=v;
            for (int j=0;j<16;++j) {
                if (v[j]>0) pattern[t] |= 1u<<j;
                h[j] = std::max(0.,v[j]);
            }
        }
    }

    // In this final affine segment the target wins on one interval.
    void finish(double left, double right, const Vec& h, const Vec& slope) {
        Vec a,b;
        multiply(w+272,0.,h,a,10);
        multiply(w+272,0.,slope,b,10);
        double lower[2]{left,left}, upper[2]{right,right};
        for (int j=0;j<10;++j) if (j!=y) {
            double c = a[y]-a[j], d = b[y]-b[j];
            for (int k=0;k<1+(j!=pos);++k) {
                if (d>0) lower[k]=std::max(lower[k],-c/d);
                else if (d<0) upper[k]=std::min(upper[k],-c/d);
                else if (c<0 || (c==0 && j<y)) upper[k]=left;
            }
        }
        for (int k=0;k<2;++k) if (upper[k]>lower[k]) {
            out[k] += (cdf(mu+upper[k])-cdf(mu+lower[k]))/mass;
        }
        ++out[2];
    }

    void step(int t, double left, double right, const Vec& h, const Vec& slope) {
        Vec a,b;
        if (t==pos) {
            a=initial;
            std::copy_n(w,16,b.begin());
        } else {
            multiply(w+16,x[t],h,a,16);
            multiply(w+16,0.,slope,b,16);
        }
        bool free = mode & (t==pos ? 1 : 2);
        double knots[18]{left};
        int k=1;
        if (free) {
            for (int j=0;j<16;++j) if (b[j]!=0) {
                double r = -a[j]/b[j];
                if (r>left && r<right) knots[k++]=r;
            }
            std::sort(knots+1,knots+k);
        }
        knots[k]=right;
        for (int i=0;i<k;++i) if (knots[i+1]>knots[i]) {
            Vec c{},d{};
            double m=.5*(knots[i]+knots[i+1]);
            for (int j=0;j<16;++j) {
                bool pass = free ? a[j]+m*b[j]>0 : bool(pattern[t] & (1u<<j));
                if (pass) {c[j]=a[j]; d[j]=b[j];}
            }
            if (t==9) finish(knots[i],knots[i+1],c,d);
            else step(t+1,knots[i],knots[i+1],c,d);
        }
    }

    void solve(double *result) {
        mu=x[pos];
        mass=cdf(hi)-cdf(lo);
        center();
        for (mode=0;mode<4;++mode) {
            out=result+3*mode;
            step(pos,lo-mu,hi-mu,Vec{},Vec{});
            out[1]-=out[0];
        }
    }
};
}

extern "C" void integrate(int n, const double *w, const double *x, const int* rank,
                          const double *lower, double *out) {
    for (int i=0;i<n;++i,x+=10,rank+=10,out+=12) {
        Sweep s{w,x,rank[4],rank[1]};
        s.lo=lower[i];
        s.hi=x[rank[3]];
        s.solve(out);
    }
}
