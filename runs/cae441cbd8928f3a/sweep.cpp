// CPU FP64 AdamW and a Gaussian hitting-time certificate for the two-step model.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

using std::abs;
using std::max;
using std::min;
using Vector = std::array<double,10>;
struct State { Vector w,m,v; };
static_assert(sizeof(State)==30*sizeof(double));
constexpr double pi = 3.14159265358979323846;

static Vector grad(const Vector& w, const double* data, int batch) {
    double d0=w[8]-w[6], d1=w[9]-w[7];
    double b0=0,b1=0,c0=0,c1=0,c2=0,c3=0,e0=0,e1=0;
    for (int i=0; i<batch; ++i) {
        double x=data[2*i], y=data[2*i+1];
        double h0=max(0.,x*w[0]), h1=max(0.,x*w[1]);
        double u=max(0.,y*w[0]+w[2]*h0+w[3]*h1);
        double v=max(0.,y*w[1]+w[4]*h0+w[5]*h1);
        double t=x<y ? 1. : -1., z=t*(d0*u+d1*v);
        double a=std::exp(-abs(z)), dz=t*(z>0?1.:a)/(1.+a);
        double r0=u>0?dz*d0:0., r1=v>0?dz*d1:0.;
        b0+=r0*y + (h0>0 ? (r0*w[2]+r1*w[4])*x : 0.);
        b1+=r1*y + (h1>0 ? (r0*w[3]+r1*w[5])*x : 0.);
        c0+=r0*h0; c1+=r0*h1; c2+=r1*h0; c3+=r1*h1;
        e0+=dz*u; e1+=dz*v;
    }
    Vector g={b0,b1,c0,c1,c2,c3,-e0,-e1,e0,e1};
    for (auto& a:g) a/=batch;
    return g;
}

// atan(y/x), x>0. Reduce to |t| <= 3/7 before the alternating series.
static double angle(double y, double x) {
    double a=abs(y), b=x;
    bool flip=a>b;
    if (flip) std::swap(a,b);
    bool shift=a>.4*b;
    double t=shift ? (a-b)/(a+b) : a/b;
    double z=-t*t,p=1./29;
    for (int j=27;j>0;j-=2) p=1./j+z*p;
    double v=(shift?pi/4:0.)+t*p;
    return std::copysign(flip?pi/2-v:v,y);
}

struct Interval {
    double lo=-pi/2,hi=pi/2;
    void cut(double p, double b, double e, double& err) {
        if (abs(p)<=e) { err=10; return; }
        err+=4*e/max(abs(p),abs(b));
        if (p>0) lo=max(lo,angle(-b,p));
        else hi=min(hi,angle(b,-p));
    }
    double contribution(double t) const {
        return hi<=lo ? 0 : abs(lo-t)-abs(hi-t);
    }
};

static double accuracy(const Vector& w, double& err) {
    double scale=1.;
    for (double x:w) {
        assert(std::isfinite(x) && abs(x)<1e6);
        scale=max(scale,abs(x));
    }
    err=1.e-10;
    double d0=w[8]-w[6],d1=w[9]-w[7];
    if (d0<=0 && d1<=0) return .5;
    double e=64*std::numeric_limits<double>::epsilon()*scale*scale*scale;
    bool complement=d0>0 && d1>0;
    double a=0;
    for (int s:{-1,1}) {
        double h0=max(0.,s*w[0]), h1=max(0.,s*w[1]);
        double c0=w[2]*h0+w[3]*h1,c1=w[4]*h0+w[5]*h1;
        Interval I;
        if (complement) {
            I.cut(-w[0],-c0,e,err);
            I.cut(-w[1],-c1,e,err);
        } else {
            if (d0>0) I.cut(w[0],c0,e,err);
            else I.cut(w[1],c1,e,err);
            I.cut(d0*w[0]+d1*w[1], d0*c0+d1*c1,e,err);
        }
        a+=I.contribution(s*pi/4);
    }
    return .5+(complement?-a:a)/(2*pi);
}

struct Summary {
    int first, hit, consecutive=0, nearest=-1, peakAt=-1;
    double high=-1, end=0, slack=1, maxerr=0, atHit=-1;
    int lastBlocked=-1,same=0,noRead=0;
    void check(const Vector& w, int t, int stride, int span, double target) {
        double error, y=accuracy(w,error);
        end=y;
        if (t<hit) {
            if ((w[0]>=0 && w[1]>=0) || (w[0]<=0 && w[1]<=0)) {
                same+=stride; lastBlocked=t;
            } else if (w[8]<=w[6] && w[9]<=w[7]) { noRead+=stride; lastBlocked=t; }
        }
        if (abs(y-target)-error<slack) { slack=abs(y-target)-error; nearest=t; }
        maxerr=max(maxerr,error);
        if (y>high) { high=y; peakAt=t; }
        if (y>=target) {
            first=min(first,t);
            consecutive+=stride;
            if (consecutive>=span && t<hit) { hit=t; atHit=y; }
        } else consecutive=0;
    }
    void save(double* o) const {
        double a[]={double(first),double(hit),high,double(peakAt),end,slack,double(nearest),maxerr,atHit,double(lastBlocked),double(same),double(noRead)};
        std::copy_n(a,12,o);
    }
};

struct Update { double shrink,rate,den,u,v,fastDen; };
struct Tour {
    int blocks,len,horizon,batch,stride,mode,span;
    double target;
    const double* data;
    std::vector<Update> step;
    std::vector<Vector> frozen;

    void init(const Vector& w) {
        for (int t=0;t<horizon;t+=stride) {
            double lr=0;
            for (int i=t;i<t+stride;++i)
                lr+=.04/std::sqrt(2.) * min(i/16384.,1.) * max(.01,std::pow(.01,2.*i/1048576.));
            step.push_back({1-.001*lr,lr/(1-std::pow(.9,t+stride)),1/std::sqrt(1-std::pow(.999,t+stride)),
                            std::pow(.9,stride),std::pow(.999,stride),1/std::sqrt(1-std::pow(.9,t+stride))});
        }
        if (mode==2) for(int j=0;j<=blocks;++j) frozen.push_back(grad(w,data+2*j*batch,batch));
    }

    // mode 0 uses each physical batch. Forecasts use block representatives.
    // 1 transports both moments, 2 freezes the gradient, 3 uses sign, 4 shortens v, 5 forgets m.
    void advance(State& S, Summary& Q, int begin, int end, int block, double* trace) const {
        for (int t=begin;t<end;t+=stride) {
            const Update& u=step[t/stride];
            int index=mode?block:block*len+t-begin;
            Vector g=mode==2 ? frozen[block] : grad(S.w,data+2*index*batch,batch);
            for (int i=0;i<10;i++) {
                auto& m=S.m[i]; auto& v=S.v[i];
                m=u.u*m+(stride==1?.1:1-u.u)*g[i];
                v=mode==4 ? u.u*v+(1-u.u)*g[i]*g[i] : u.v*v+(stride==1?.001:1-u.v)*g[i]*g[i];
                double change=u.rate*m/(u.den*std::sqrt(v)+1e-8);
                if (mode==3) change=(1-u.shrink)*1000*g[i]/(abs(g[i])+1e-8);
                if (mode==4) change=u.rate*m/(u.fastDen*std::sqrt(v)+1e-8);
                if (mode==5) change=(1-u.shrink)*1000*g[i]/(u.den*std::sqrt(v)+1e-8);
                S.w[i]=u.shrink*S.w[i]-change;
            }
            Q.check(S.w,t+stride,stride,span,target);
            if (trace) {
                std::copy_n(S.w.data(),10,trace+11*(t+stride));
                trace[11*(t+stride)+10]=Q.end;
            }
        }
    }
};

// Sorted orders share the entire state and hit history at a common prefix.
extern "C" long sweep(int blocks,int k,int len,int H,int b,int stride,int mode,int span,double target,
        const double* data,const State* start,int n,const int* orders,double* out,
        State* release,State* terminal,double* trace) {
    assert(H%stride==0 && len%stride==0);
    Tour T{blocks,len,H,b,stride,mode,span,target,data,{},{}};
    T.init(start->w);
    std::vector<State> states(k+1); states[0]=*start;
    std::vector<Summary> stats(k+1); stats[0]={H+1,H+1};
    stats[0].check(start->w,0,1,span,target);
    long work=0;
    for (int j=0;j<n;++j) {
        int p=0;
        if (j) while (p<k && orders[j*k+p]==orders[(j-1)*k+p]) ++p;
        for (;p<k;++p) {
            states[p+1]=states[p]; stats[p+1]=stats[p];
            T.advance(states[p+1],stats[p+1],p*len,(p+1)*len,orders[j*k+p],trace);
            work+=len/stride;
        }
        release[j]=states[k];
        stats[k].save(out+j*24);
        auto S=states[k]; auto Q=stats[k];
        T.advance(S,Q,k*len,H,blocks,trace);
        work+=(H-k*len)/stride;
        terminal[j]=S;
        Q.save(out+j*24+12);
    }
    return work;
}

extern "C" void continue_from(int t,int H,int b,int n,int span,double target,const double* data,
                const State* starts,double* out,State* terminal) {
    Tour T{0,0,H,b,1,0,span,target,data,{},{}};
    T.init(starts[0].w);
    for (int i=0;i<n;++i) {
        State S=starts[i]; Summary Q{H+1,H+1};
        Q.check(S.w,t,1,span,target);
        T.advance(S,Q,t,H,0,nullptr);
        Q.save(out+12*i); terminal[i]=S;
    }
}

extern "C" void scores(const Vector* w,int n,double* out) {
    for(int i=0;i<n;i++) out[2*i]=accuracy(w[i],out[2*i+1]);
}
