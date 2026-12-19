#include "polar.h"
#include "../../az/tiny.cpp"
#include "gradient.h"

// State, bias-corrected learning rate, and the within-batch gradient variance.
struct State { double w[N], m[N], v[N]; };
struct Rate { double decay, step, bias; };
struct Force { double g[N], var[N]; };
enum Mode { Full, Square, Second, First, FlipV, Native, Race };

static inline void moments(const double *w, const double *table, Force &u, bool race=false) {
    u={};
    if (race) {
        for(int i=0;i<2;i++) {
            double d=w[8+i]-w[6+i];
            u.g[i]=d/(4*std::sqrt(M_PI));
            u.g[8+i]=w[i]/(4*std::sqrt(M_PI));
            u.g[6+i]=-u.g[8+i];
            u.var[i]=d*d/8;
            u.var[6+i]=u.var[8+i]=w[i]*w[i]/8;
        }
    } else field(w,table,u.g,u.var);
    for(int i=0;i<N;i++) u.var[i]=std::max(0.,u.var[i]-u.g[i]*u.g[i])/batch;
}
static __attribute__((noinline,noclone)) void propose(State &z, Rate h, const Force &u, int mode,
                           int a, int b, double r, double q, double *step) {
    double noise[N]={};
    noise[a]=r;
    noise[8+b]=q*M_SQRT1_2;
    noise[6+b]=-noise[8+b];
    for(int i=0;i<N;i++) {
        double g=u.g[i], x=noise[i], y=noise[(mode==FlipV && i>=6)?i^1:i];
        double gm=(mode==Second || mode==Square) ? g : g+x;
        double gv=(mode==First ? g*g : mode==Square ? g*g+y*y : (g+y)*(g+y)) + u.var[i];
        z.m[i]=.9*z.m[i]+.1*gm;
        z.v[i]=.999*z.v[i]+.001*gv;
        step[i]=-h.decay*z.w[i]-h.step*z.m[i]/(h.bias*std::sqrt(z.v[i])+1.e-8);
    }
}
static __attribute__((noinline,noclone)) void apply(State &z, const double *step) {
    for(int i=0;i<N;i++) z.w[i]+=step[i];
}

extern "C" void compare(int n,const double *x,const double *w,double *out) {
    Inputs in;
    for(int t=0;t<n;t++,w+=N,out+=20) {
        in.order(x+t*2*batch);
        backward(w,in,out);
        gradient(w,x+t*2*batch,out+10,true,true);
    }
}
extern "C" void exp_test(int n,const double *x,double *y) {
    for(int i=0;i<n;i+=8) _mm512_storeu_pd(y+i,exponential(_mm512_loadu_pd(x+i)));
}

// Untreated trajectory. Original gradient and half-difference norms, divided by sqrt(2).
extern "C" void donor(int n,int block,const double *table,const Rate *rates,
                       const double *data,State *z,double *dose) {
    Inputs in;
    double half[2*batch]={};
    Force u={};
    for(int t=0;t<n;t++,dose+=10) {
        if(block<=0) {
            const double *x=data+2*batch*t;
            if(block==0) {
                in.order(x);
                backward(z->w,in,u.g);
                in.order(x,batch/2);
                backward(z->w,in,u.var);
            } else {
            gradient(z->w,x,u.g,true,true);
            std::copy_n(x,batch/2,half);
            std::copy_n(x+batch,batch/2,half+batch);
            gradient(z->w,half,u.var,true,true);
            }
        } else if(t%block==0) moments(z->w,table,u);
        double power=0.,variance=0.;
        for(int i=0;i<N;i++) {
            double h=u.g[i];
            double d=2*u.var[i]-h;
            double var=block>0 ? u.var[i] : d*d;
            double sq=h*h+(block>0 ? var : 0.);
            power+=sq;
            variance+=var;
            if(i<2 || i>=8) {
                int j=i<2 ? i : i-6;
                double factor=i<2 ? 1. : M_SQRT2;
                dose[2+j]=factor*std::sqrt(sq);
                dose[6+j]=factor*std::sqrt(var);
            }
            if(block<=0) u.var[i]=0.;
        }
        dose[0]=std::sqrt(.5*power);
        dose[1]=std::sqrt(.5*variance);
        double step[N];
        propose(*z,rates[t],u,Native,0,0,0.,0.,step);
        apply(*z,step);
    }
}

struct Arm { int mode, i, j, block, match, ref, swap, local; };
struct Info {
    double path[4], max_error, zeros, alt[N];
    double power[2], weighted[2], over[2], norm, floored, trials, residual;
    double extra[N], square[N], shift[N];
};
static inline double length(const double *x,int lo,int hi) {
    double v=0.;
    for(int i=lo;i<hi;i++) v+=x[i]*x[i];
    return std::sqrt(v);
}
static inline void match(double *x,const double *ref,int n,Info &stats) {
    const int stop[]={0,2,6,10};
    for(int layer=0;layer<n;layer++) {
        int a=stop[layer],b=n==1 ? 10 : stop[layer+1];
        double actual=length(x,a,b),target=length(ref,a,b);
        if(actual>0.) for(int i=a;i<b;i++) x[i]*=target/actual;
        else if(target>0.) ++stats.zeros;
        stats.max_error=std::max(stats.max_error,std::abs(length(x,a,b)-target)/(target+1.e-16));
    }
}
struct Event { int first[4], last[4], count[4]; };
static inline int bits(const double *w) {
    return (w[0]>0)|((w[1]>0)<<1)|((w[8]>w[6])<<2)|((w[9]>w[7])<<3);
}
static inline void flips(Event &e, int t, int old, const double *w) {
    int mask=old^bits(w);
    for(int i=0;i<4;i++) if(mask&(1<<i)) {
        e.first[i]=e.first[i] ? e.first[i] : t+1;
        e.last[i]=t+1;
        e.count[i]++;
    }
}

// block>0 is a blind or assigned-sign population forecast. 0 fast, -1 stock gradients.
extern "C" void run(int start,int n,int arms,int window,int block,int blind,const double *table,
                     const Rate *rates,const double *data,const Arm *cfg,const double *dose,
                     const double *sign,const int *draw,State *all,Event *ev,Info *info,double *path) {
    Force f[128]={};
    Inputs in,half;
    bool use_half=false;
    for(int k=0;k<arms;k++) use_half|=std::abs(cfg[k].local)==2;
    double steps[128][N];
    for(int t=start;t<start+n;t++) {
        if(block==0) in.order(data+2*batch*(t-start));
        if(use_half && t<window) half.order(data+2*batch*(t-start),batch/2);
        for(int k=0;k<arms;k++) {
            auto &z=all[k];
            auto &stats=info[k];
            auto &m=cfg[k];
            auto &u=f[k];
            if(block==0) backward(z.w,in,u.g);
            else if(block<0) gradient(z.w,data+2*batch*(t-start),u.g,true,true);
            else if(t==start || t%block==0) moments(z.w,table,u,m.mode==Race);
            int a=m.i,b=m.j,mode=m.mode;
            double r=0.,q=0.;
            if(t<window && mode!=Native) {
                auto s=dose+2*(window*k+t);
                if(blind && block>0) {
                    mode=Square;
                    r=s[0]; q=s[1];
                } else {
                    r=sign[t*2]*s[0];
                    q=sign[t*2+1]*s[1];
                }
                if(m.local==1) {
                    double v=1.e300;
                    for(int i:{0,1,8,9}) {
                        double d=std::abs(u.g[i]);
                        if(block>0) d=std::sqrt(d*d+u.var[i]);
                        v=std::min(v,i<2 ? d : M_SQRT2*d);
                    }
                    r*=v; q*=v;
                }
                if(m.block>0) {
                    int which=draw[t/m.block];
                    a^=which; b^=which;
                }
                if(m.swap && t<std::abs(m.swap)) {
                    auto alt=info[k].alt;
                    for(int i=0;i<N;i++) {
                        bool moved=m.swap>0 && (i==6+(b^1) || i==8+(b^1));
                        double g=u.g[i]+(moved ? (i>=8 ? 1. : -1.)*q*M_SQRT1_2 : 0.);
                        alt[i]=.999*alt[i]+.001*g*g;
                    }
                }
            }
                if(t<window && mode!=Native && block<=0) {
                    for(int i=0;i<N;i++) {
                        double g=u.g[i];
                        int j=(mode==FlipV && i>=6)?(b^1):b;
                        double p=i==a ? r : i==8+b ? q*M_SQRT1_2 : i==6+b ? -q*M_SQRT1_2 : 0.;
                        double v=i==a ? r : i==8+j ? q*M_SQRT1_2 : i==6+j ? -q*M_SQRT1_2 : 0.;
                        stats.norm+=g*g;
                        stats.square[i]=.999*stats.square[i]+.001*v*v;
                        stats.extra[i]=.999*stats.extra[i]+.001*v*(2*g+v);
                        stats.shift[i]=.9*stats.shift[i]+.1*p;
                    }
                    stats.power[0]+=r*r; stats.power[1]+=q*q;
                    stats.weighted[0]=.999*stats.weighted[0]+.001*r*r;
                    stats.weighted[1]=.999*stats.weighted[1]+.001*q*q;
                    stats.over[0]+=std::abs(r)>std::abs(u.g[a])*(1.+1.e-14);
                    stats.over[1]+=std::abs(q)>M_SQRT2*std::abs(u.g[8+b])*(1.+1.e-14);
                }
            propose(z,rates[t],u,mode,a,b,r,q,steps[k]);
            // Estimate the endogenous sampling term on the recipient, using
            // the two disjoint halves. Clip the subtraction to keep v positive.
            if(std::abs(m.local)==2 && t<window) {
                double ghalf[N];
                backward(z.w,half,ghalf);
                auto h=rates[t];
                for(int i:{a,6+b,8+b}) {
                    double d=2*ghalf[i]-u.g[i];
                    auto &v=stats.alt[i];
                    v=.999*v+.001*d*d;
                    double cap=.75*z.v[i];
                    stats.floored+=v>cap;
                    stats.trials++;
                    stats.residual+=v>cap ? v-cap : 0.;
                    double actual=z.v[i]+(m.local>0?1.:-1.)*std::min(v,cap);
                    steps[k][i]=-h.decay*z.w[i]-h.step*z.m[i]/(h.bias*std::sqrt(actual)+1.e-8);
                    if(t+1==window) z.v[i]=actual;
                }
            }
        }
        for(int k=0;k<arms;k++,path+=N) {
            auto &z=all[k];
            auto &m=cfg[k];
            auto &stats=info[k];
            auto x=steps[k];
            int before=bits(z.w);
            if(m.match) match(x,steps[m.ref],m.match,stats);
            for(int j=0;j<4;j++) {
                const int lo[]={0,2,6,0},hi[]={2,6,10,10};
                stats.path[j]+=length(x,lo[j],hi[j]);
            }
            apply(z,x);
            if(t+1==std::abs(m.swap))
                for(int i=m.swap>0?6:0;i<N;i++) z.v[i]=stats.alt[i];
            flips(ev[k],t,before,z.w);
            std::copy_n(z.w,N,path);
        }
    }
}
