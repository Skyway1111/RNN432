#include <algorithm>
#include <cmath>
#include <cstring>
constexpr int M=1024;
enum {A,B,C,K,L,J,D,E,N};
struct State { double w[N], m[N], v[N]; };
struct Grad { double g[N], cross; };

static __attribute__((noinline)) Grad grad(const double *w, const double *xy) {
    double own=0, cross=0, b=0, c=0, k=0, l=0, j=0, d=0, e=0;
    #pragma omp simd reduction(+:own,cross,b,c,k,l,j,d,e)
    for (int i=0;i<M;i++) {
        double x=xy[i], y=xy[M+i], r=std::max(0., w[A]*x), s=std::max(0., w[B]*x);
        double u=std::max(0., w[A]*y+w[J]*s+w[L]*r);
        double z=std::max(0., w[B]*y+w[K]*s+w[C]*r);
        double sign=y<x ? -1. : 1., margin=sign*(w[D]*u+w[E]*z);
        double f=std::exp(-std::abs(margin));
        double dl=sign*(margin>0 ? 1. : f)/(1.+f);
        double h=u>0 ? dl*w[D] : 0., g=z>0 ? dl*w[E] : 0.;
        d+=dl*u; e+=dl*z;
        c+=g*r; k+=g*s; l+=h*r; j+=h*s;
        b+=g*y+(s>0 ? (h*w[J]+g*w[K])*x : 0.);
        own+=h*(y+(r>0 ? w[L]*x : 0.));
        cross+=r>0 ? g*w[C]*x : 0.;
    }
    return {{(own+cross)/M,b/M,c/M,k/M,l/M,j/M,d/M,e/M},cross/M};
}

struct Clock {
    double lr, decay, rate, scale;
    explicit Clock(int t) {
        lr=.04/std::sqrt(2.)*std::min(t/16384.,1.)*std::max(std::pow(.01,2.*t/1048576.),.01);
        decay=1.-.001*lr;
        rate=lr/(1.-std::pow(.9,t+1));
        scale=1./std::sqrt(1.-std::pow(.999,t+1));
    }
};

static __attribute__((noinline)) void update(State& s, Clock h, Grad f) {
    for (int i=0;i<N;i++) {
        s.m[i]=.9*s.m[i]+.1*f.g[i];
        s.v[i]=.999*s.v[i]+.001*f.g[i]*f.g[i];
        double r=(i>=D ? 2. : 1.)*h.rate;
        s.w[i]=h.decay*s.w[i]-r*s.m[i]/(h.scale*std::sqrt(s.v[i])+1e-8);
    }
}

extern "C" void native(int t,int steps, const double *xy, State* s, State* out) {
    for(int i=0;i<steps;i++,xy+=2*M) {
        update(*s,Clock(t+i),grad(s->w,xy));
        if(out) out[i]=*s;
    }
}

#include "edits.h"
#include "field.h"

extern "C" void moments(int n,int precise, const double *w, const Radial *table, const double *noise, Moments* out) {
    for(int i=0;i<n;i++,noise+=24,w+=N)
        out[i]=precise ? field<true>(w,table,noise) : field(w,table,noise);
}

static inline void averaged(State& s, Clock h, const Moments& f) {
    for(int i=0;i<N;i++) {
        s.m[i]=.9*s.m[i]+.1*f.avg.g[i];
        s.v[i]=.999*s.v[i]+.001*f.square[i];
        double r=(i>=D ? 2. : 1.)*h.rate;
        s.w[i]=h.decay*s.w[i]-r*s.m[i]/(h.scale*std::sqrt(s.v[i])+1e-8);
    }
}

extern "C" void evolve(int t, int n,int mode,const Radial *table, const double *noise, State* s,State* out) {
    double c=s->w[C];
    for(int i=0;i<n;i++,noise+=24) {
        auto f=field(s->w,table,noise);
        Clock h(t+i);
        auto g=f.draw;
        if(mode==1) averaged(*s,h,f);
        else {
            if(mode==2)g.g[A]-=g.cross;
            if(mode==8&&i<128)g.g[A]=g.cross;
            if(mode==3&&s->w[A]<0)g.g[A]-=g.cross;
            if(mode==4&&s->w[A]>0)g.g[A]-=g.cross;
            if((mode==6||mode==7)&&i>=8) {
                double past=i==8?c:out[i-9].w[C];
                g.g[A]+=delayed(*s,g,past)*(mode==6?1.:-1.);
            }
            update(*s,h,g);
            if(mode==5)s->w[C]=c;
        }
        out[i]=*s;
    }
}
#include "window.h"
