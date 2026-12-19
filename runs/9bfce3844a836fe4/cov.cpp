// Native AdamW for all sites, then replace selected coordinates at their own incoming state.
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int B=1024;
constexpr double width=.049126849769467254; // tan(pi/64)
enum Arm { N,R,V,S,KA,KC,T,KB,KO,KR,All,I,IA,IC,IAC,Hi,Lo,Coin,Early,Late,Block,M3,M2,A,C,Count };
struct State { double w[10],m[10],v[10]; };
using Train=void(*)(int,int,int,const double*,double*,double*,const int*);
struct Choice { int coin,block,tie,permutation,partition; };
struct Audit { double keep,kept2,total2,ties; };
struct Grad { double x[10]; };
static_assert(sizeof(State)==30*sizeof(double) && sizeof(Choice)==5*sizeof(int));

Grad wedge(const double *w,const double *x,const double *y,int n) {
    const double d=w[8]-w[6], e=w[9]-w[7];
    double i=0,j=0,a=0,b=0,c=0,h=0,r=0,s=0;
    #pragma omp simd reduction(+:i,j,a,b,c,h,r,s)
    for(int l=0;l<n;l++) {
        double u=x[l],v=y[l], p=std::max(0.,u*w[0]),q=std::max(0.,u*w[1]);
        double m=std::max(0.,w[0]*v+w[2]*p+w[3]*q);
        double f=std::max(0.,w[1]*v+w[4]*p+w[5]*q);
        double sign=v<u ? -1. : 1., z=sign*(d*m+e*f);
        double den=std::exp(-std::abs(z));
        double t=sign*(z>0. ? 1. : den)/(1.+den);
        double y0=m>0. ? d*t : 0., y1=f>0. ? e*t : 0.;
        i+=y0*v+(p>0. ? (y0*w[2]+y1*w[4])*u : 0.);
        j+=y1*v+(q>0. ? (y0*w[3]+y1*w[5])*u : 0.);
        a+=y0*p; b+=y0*q; c+=y1*p; h+=y1*q;
        r+=m*t; s+=f*t;
    }
    return {i/B,j/B,a/B,b/B,c/B,h/B,-r/B,-s/B,r/B,s/B};
}

void step(Arm mode, int t, int k, const State &old, State &s, int start, int stop,
          const double *pool, int stride, const Choice &z, Audit &audit, double lr, double bias) {
    if(mode==N) return;
    int K=2+3*k, j=1-k, c=3+k;
    int source[10]={};
    source[K]=1;
    switch(mode) {
        case KA: source[j]=1; break;
        case KC: source[c]=1; break;
        case T: source[j]=source[c]=1; break;
        case A: source[K]=0; source[j]=1; break;
        case C: source[K]=0; source[c]=1; break;
        case KB: source[k]=1; break;
        case KO: std::fill(source+6,source+10,1); break;
        case KR: std::fill(source+2,source+6,1); break;
        case All: std::fill(source,source+10,1); break;
        case I: source[j]=2; source[c]=3; break;
        case IA: source[j]=1; source[c]=3; break;
        case IC: source[j]=2; source[c]=1; break;
        case IAC: source[j]=source[c]=2; break;
        case Coin: if(!z.coin) return; break;
        case Block: if(!z.block) return; break;
        case Early: if(t>=12288) return; break;
        case Late: if(t<12288) return; break;
        case M3: case M2: {
            constexpr int order[][3]={{1,2,3},{1,3,2},{2,1,3},{2,3,1},{3,1,2},{3,2,1}};
            auto p=order[z.permutation];
            source[K]=p[0];
            if(mode==M3) {
                source[j]=z.partition==0 ? p[0] : p[1];
                source[c]=z.partition==0 ? p[0] : p[2];
            } else {
                source[j]=z.partition==0 ? p[0] : p[1];
                source[c]=z.partition==0 ? p[2] : z.partition==1 ? p[0] : p[1];
            }
            break;
        }
        default: break;
    }
    Grad near[4];
    bool contrast=mode==Hi || mode==Lo;
    bool need[]={true,contrast,contrast,contrast};
    for(int a:source) need[a]=true;
    for(int a=0;a<4;a++) if(need[a]) {
        const double *x=pool+2*a*stride+start;
        near[a]=wedge(old.w,x,x+stride,stop-start);
    }
    if(contrast) {
        double u=std::abs(near[1].x[K]-near[0].x[K]);
        double v=std::abs(near[3].x[K]-near[2].x[K]);
        bool large=u>v || (u==v && z.tie);
        audit.ties+=u==v;
        audit.total2+=u*u;
        if(large==(mode==Hi)) {
            audit.kept2+=u*u;
            audit.keep+=1;
            return;
        }
    }
    for(int l=0;l<10;l++) if(source[l]) {
        double delta=near[source[l]].x[l]-near[0].x[l];
        if(mode!=R) {
            double g=10.*(s.m[l]-.9*old.m[l])+delta;
            s.v[l]=.999*old.v[l]+.001*g*g;
        }
        if(mode!=V) s.m[l]+=.1*delta;
        s.w[l]=(1.-.001*lr)*old.w[l]-lr*s.m[l]/(bias*std::sqrt(s.v[l])+1.e-8);
    }
}
} // namespace

extern "C" int extract(const double *x,int steps,int p,int *cuts,double *out) {
    int n=0;
    cuts[0]=0;
    for(int t=0;t<steps;t++,x+=2*B) {
        for(int i=0;i<B;i++) if(std::abs(x[i]-x[B+i])<width*p*(x[i]+x[B+i])) {
            out[n]=x[i];
            out[steps*B+n++]=x[B+i];
        }
        cuts[t+1]=n;
    }
    return n;
}

extern "C" void run(Train train,int t,int steps,int n,int k,const int *modes,const double *x,
                    const int *cuts,const double *pool,const Choice *choice,
                    State *state,State *trace,Audit *audit) {
    const int release[2*Count]={};
    double scratch[10*Count];
    for(int h=0;h<steps;h++,t++,x+=2*B,trace+=n) {
        std::memcpy(trace,state,n*sizeof(State));
        train(t,1,n,x,trace->w,scratch,release);
        double lr=.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.);
        double bias=1./std::sqrt(1.-std::pow(.999,t+1));
        for(int l=0;l<n;l++) {
            step(Arm(modes[l]),t,k,state[l],trace[l],cuts[h],cuts[h+1],
                 pool,cuts[steps],choice[h],audit[l],lr,bias);
        }
        state=trace;
    }
}
