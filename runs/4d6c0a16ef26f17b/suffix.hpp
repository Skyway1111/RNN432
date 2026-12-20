#pragma once
#include "rules.hpp"

inline void project(const Net& w,int on,const double* d,double* b,double* m) {
    for(int i=0;i<D;i++) {
        double u=0,v=0;
        for(int bits=on;bits;bits&=bits-1) {
            int j=first(bits);
            u+=w.r[i][j]*d[j]; v+=w.r[i][j]*w.a[j];
        }
        b[i]=u; m[i]=v;
    }
}
inline void eval(const double* b,const double* m,double x,double* d) {
    for(int i=0;i<D;i++) d[i]=b[i]+m[i]*x;
}
inline double midpoint(double l,double h) {
    if(l==-INF) return h==INF?0.:h-1;
    return h==INF?l+1:l*.5+h*.5;
}
inline double anchor(double l,double h) {
    double p=l>=0?cdf(-l)-cdf(-h):cdf(h)-cdf(l);
    double v=(std::exp(-l*l/2)-std::exp(-h*h/2))/std::sqrt(2*M_PI);
    if(p>0 && v>p*l && v<p*h) return v/p;
    return midpoint(l,h);
}
struct Strip {
    double lo=-INF,hi=INF;
    int on;
    Strip(const Rule& r,const Knots& k,double x) {
        const Side& f=r.at(x);
        hi=f.hi;
        if(&f>r.side) lo=(&f)[-1].hi;
        on=f.on&~f.live;
        for(int bits=f.live;bits;bits&=bits-1) {
            int i=first(bits);
            bool above=x>k.t[i];
            if(above) lo=max(lo,k.t[i]); else hi=min(hi,k.t[i]);
            if(above==bool(k.positive>>i&1)) on|=1<<i;
        }
    }
};
inline Rule fixed(const Net& w,const double* b,const double* m,double l,double h,int& cut) {
    double v[D];
    eval(b,m,anchor(l,h),v);
    Knots k(w,v);
    cut=best_cut(k);
    return split(k,cut);
}
