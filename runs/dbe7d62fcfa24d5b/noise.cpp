// Use the unmodified az.tiny kernel for each native AdamW step, then apply local edits.
#include "edge.hpp"
#include <cstring>

namespace {
constexpr int B=1024, rep=16;
enum Arm { N,L,R,H,F,M,G,J,C,A,Plus,Minus,Length,Half,VL,BL,VH,BH,Rotate,Bend,Count };
struct State { double w[10], m[10], v[10]; };
struct Stats { double g2, near2, far2, h2, e2, v, raw, moved, move, rms, count, small; };
struct Event { int W, input, large, sign, gate, aux, label; };
struct Pair { const double *x, *y; int n; };
static_assert(sizeof(State)==30*sizeof(double) && sizeof(Stats)==12*sizeof(double));
using Train=void (*)(int,int,int,const double*,double*,double*,const int*);
constexpr double gain=2.04939015319192; // sqrt(63/15)
constexpr double width=.049126849769467254; // tan(pi/64)

Pair data(const double *x) { return {x,x+B,B}; }

struct Sums { double total, first; };

template<bool input=false>
Sums contribution(const double *w, int ix, Pair batch) {
    double d0=w[8]-w[6], d1=w[9]-w[7];
    int i=input ? ix : (ix-2)/2, j=input ? ix : ix%2;
    double total=0., first=0.;
    #pragma omp simd reduction(+:total,first)
    for(int b=0;b<batch.n;b++) {
        double x=batch.x[b], y=batch.y[b];
        double h=std::max(0.,w[0]*x), l=std::max(0.,w[1]*x);
        double z=std::max(0.,w[0]*y+w[2]*h+w[3]*l);
        double q=std::max(0.,w[1]*y+w[4]*h+w[5]*l);
        double t=y<x ? -1. : 1.;
        double margin=t*(d0*z+d1*q), e=std::exp(-std::abs(margin));
        double dl=t*(margin>0. ? 1. : e)/(1.+e);
        double a=z>0. ? dl*d0 : 0., c=q>0. ? dl*d1 : 0.;
        double u=i==0 ? a : c, v=j==0 ? h : l;
        double g=input ? u*y+(v>0. ? (a*w[2+j]+c*w[4+j])*x : 0.) : u*v;
        total+=g;
        first+=b%rep==0 ? g : 0.;
    }
    return {total,first};
}

// Both trajectories have their own Gaussian rotation. No information flows between them.
void rotate(const double *w, int k, const double *x, double *out, bool half) {
    double b=std::abs(w[k]);
    double a=std::max(0.,w[k]>0 ? w[1-k] : -w[1-k]);
    double r=b ? -w[2+3*k]-w[3+k]*a/b : 1.;
    double q=1./std::sqrt(2*(1.+r*r)), c=(1.+r)*q, s=(r-1.)*q;
    if(half) {
        c=std::sqrt(.5*(1.+c));
        s/=2.*c;
    }
    #pragma omp simd
    for(int i=0;i<B;i++) {
        out[i]=c*x[i]-s*x[B+i];
        out[B+i]=s*x[i]+c*x[B+i];
    }
}

template<bool rotated=false>
int mismatch(const double *a,const double *b,Pair p,Pair q,bool first=false) {
    int mask=0, step=first ? rep : 1;
    #pragma omp simd reduction(|:mask)
    for(int i=0;i<p.n;i+=step) {
        double u=p.x[i], v=p.y[i], x=rotated ? q.x[i] : u, y=rotated ? q.y[i] : v;
        double h=std::max(0.,a[0]*u), l=std::max(0.,a[1]*u);
        double f=std::max(0.,b[0]*x), g=std::max(0.,b[1]*x);
        int s=(h>0.)!=(f>0.);
        s|=(l>0.)!=(g>0.);
        s|=(a[0]*v+a[2]*h+a[3]*l>0.)!=(b[0]*y+b[2]*f+b[3]*g>0.);
        s|=(a[1]*v+a[4]*h+a[5]*l>0.)!=(b[1]*y+b[4]*f+b[5]*g>0.);
        if(rotated) s|=2*((v<u)!=(y<x));
        mask|=s;
    }
    return mask;
}

void compare(Event &e, State *s, int t) {
    double d=0.;
    for(int i=0;i<10;i++) {
        double x=std::abs(s[0].w[i]-s[1].w[i]);
        d=std::max(d,x);
        if(i<2) {
            if(x>1.e-9 && e.input>t) e.input=t;
            if(x>.01 && e.large>t) e.large=t;
            if((s[0].w[i]>0.)!=(s[1].w[i]>0.) && e.sign>t) e.sign=t;
        }
    }
    if(d>1.e-9 && e.W>t) e.W=t;
}

struct Clock {
    double lr, bias;
    double step(double m,double v) const { return -lr*m/(bias*std::sqrt(v)+1.e-8); }
};

void edit(Arm mode,int k,const State &prev,State &s,Clock c,Pair old,Pair fresh,
          const double *table,double z,Stats *stat, double *check) {
    int K=2+3*k;
    int site=mode==J ? 5-3*k : mode==C ? 3+k : mode==A ? 1-k : K;
    if(mode==Half) {
        for(int i=0;i<10;i++) s.w[i]=.5*(s.w[i]+prev.w[i]);
        return;
    }
    double g=10.*(s.m[site]-.9*prev.m[site]);
    double delta=0., near=0., b=0., u=0.;
    if(mode==M || mode==G) {
        auto r=population(prev.w,k,table);
        double target=r.mean;
        if(mode==G) target+=z*std::sqrt(std::max(0.,(r.second-r.mean*r.mean)/B));
        delta=target-g;
    } else {
        auto a=mode==A ? contribution<true>(prev.w,site,old) : contribution(prev.w,site,old);
        auto h=mode==A ? contribution<true>(prev.w,site,fresh) : contribution(prev.w,site,fresh);
        near=a.total/B;
        b=h.total/(B*rep);
        u=h.first/B;
        double factor=mode==H || mode==VH || mode==BH ? gain : mode==R ? 1. : mode==F ? -1. : 0.;
        delta=(b-near)+factor*(u-b);
    }
    if(stat) {
        double d=g+delta;
        stat->g2+=g*g;
        stat->near2+=near*near;
        stat->far2+=(g-near)*(g-near);
        stat->h2+=d*d;
        stat->e2+=delta*delta;
        stat->v+=s.v[site];
        stat->raw+=g;
        stat->moved+=d;
        stat->move+=std::abs(s.w[site]-prev.w[site]);
        stat->rms+=delta;
        stat->count+=old.n;
        stat->small+=(u-b)*(u-b);
    }
    if(mode==N) return;
    double move=c.step(.1*delta,s.v[site]);
    if(mode==Plus || mode==Minus) {
        s.w[5-3*k]+=mode==Plus ? move : -move;
    } else if(mode==Length) {
        double v[10], a=0., b=0.;
        for(int i=0;i<10;i++) {
            v[i]=c.step(s.m[i],s.v[i]);
            a+=v[i]*v[i];
            double u=v[i]+(i==K ? move : 0.);
            b+=u*u;
        }
        if(a==0.) { if(b!=0.) check[1]++; return; }
        double x=std::sqrt(a), y=std::sqrt(b);
        double change=move*(2.*v[K]+move)/(x*(x+y)), length=0.;
        for(int i=0;i<10;i++) {
            s.w[i]+=change*v[i];
            length+=std::pow((1.+change)*v[i],2);
        }
        check[0]=std::max(check[0],std::abs(std::sqrt(length)-y)/std::max(y,1.e-20));
    } else if(mode==VL || mode==VH || mode==BL || mode==BH) {
        double before=c.step(s.m[K],s.v[K]);
        if(mode==BL || mode==BH) s.m[K]+=.1*delta;
        s.v[K]=.999*prev.v[K]+.001*(g+delta)*(g+delta);
        s.w[K]+=c.step(s.m[K],s.v[K])-before;
    } else {
        s.m[site]+=.1*delta;
        s.w[site]+=move;
    }
}
} // namespace

extern "C" void inspect(const double *w,int k,const double *lookup,double *out) {
    Moments a=population(w,k,lookup);
    out[0]=a.mean;
    out[1]=a.second;
}

extern "C" int wedge(const double *x,int n,int p,int *cuts,double *out) {
    int m=0;
    cuts[0]=0;
    for(int t=0;t<n;t++,x+=2*B) {
        for(int i=0;i<B;i++) if(std::abs(x[i]-x[B+i])<width*p*(x[i]+x[B+i])) {
            out[m]=x[i];
            out[n*B+m++]=x[B+i];
        }
        cuts[t+1]=m;
    }
    return m;
}

// Modes need not all be run. Each consecutive pair is a fresh trajectory and its own twin.
extern "C" void run(Train train, int t0,int steps,int n,int k,
                    const int *modes,const double *x,const int *cuts,const double *near,
                    const double *extra,const double *z,const double *table,
                    State *s,Event *events,Stats *stats,double *trace,double *check) {
    const int release[4*Count]={};
    State old[2*Count];
    double scratch[20*Count], rotated[2][2*B];
    int nplain=n;
    while(nplain && modes[nplain-1]>=Rotate) --nplain;
    for(int l=0;l<steps;l++,x+=2*B) {
        int t=t0+l;
        int low=cuts[l], m=cuts[l+1]-low;
        Pair orig={near+low,near+steps*B+low,m};
        Pair aux={extra+low*rep,extra+(cuts[steps]+low)*rep,m*rep};
        Clock clock={.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.),
                     1./std::sqrt(1.-std::pow(.999,t+1))};
        std::memcpy(old,s,2*n*sizeof(State));
        train(t,1,2*nplain,x,s->w,scratch,release);
        for(int a=0;a<n;a++) {
            Arm mode=Arm(modes[a]);
            auto &e=events[a];
            if(mode>=Rotate) {
                for(int j=0;j<2;j++) {
                    int i=2*a+j;
                    rotate(old[i].w,k,x,rotated[j],mode==Bend);
                    train(t,1,1,rotated[j],s[i].w,scratch,release);
                }
            }
            if((mode<=H || mode>=Rotate) && e.W>t) {
                const double *w=old[2*a].w, *v=old[2*a+1].w;
                int diff=mode>=Rotate ? mismatch<true>(w,v,data(rotated[0]),data(rotated[1]))
                                       : mismatch(w,v,data(x),{});
                if((diff&1) && e.gate>t+1) e.gate=t+1;
                if((diff&2) && e.label>t+1) e.label=t+1;
                if(mode>=L && mode<=H && mismatch(w,v,aux,{},mode==R) && e.aux>t+1) e.aux=t+1;
            }
            if(mode<Rotate) for(int j=0;j<2;j++) {
                int i=2*a+j;
                if(j && mode==N) continue;
                edit(mode,k,old[i],s[i],clock,orig,aux,table,z[l],j ? nullptr : stats+a,check);
            }
            compare(e,s+2*a,t+1);
            if((l+1)%128==0) {
                std::memcpy(trace,s[2*a].w,10*sizeof(double));
                trace+=10;
            }
        }
    }
}
