#include <algorithm>
#include <cmath>
#include <cstring>
namespace {
constexpr int b=1024, limit=16;
struct State { double w[10],m[10],v[10]; };
using Train=void(*)(int,int,int,const double*,double*,double*,const int*);
constexpr double slope=.049126849769467254;

inline double self(const double *w,int k,double x,double y) {
    double h=std::max(0.,w[0]*x),r=std::max(0.,w[1]*x);
    double a=std::max(0.,w[0]*y+w[2]*h+w[3]*r);
    double c=std::max(0.,w[1]*y+w[4]*h+w[5]*r);
    double sign=y<x ? -1. : 1., z=sign*((w[8]-w[6])*a+(w[9]-w[7])*c);
    double e=std::exp(-std::abs(z));
    double dl=sign*(z>0. ? 1. : e)/(1.+e);
    return (k==0 ? a : c)>0 ? dl*(w[8+k]-w[6+k])*(k==0 ? h : r) : 0.;
}
}

extern "C" int extract(int n,int p,const double *data,int *cuts,int *idx) {
    int pos=0;
    cuts[0]=0;
    for(int j=0;j<n;j++,data+=2*b) {
        for(int i=0;i<b;i++) if(std::abs(data[i]-data[b+i])<slope*p*(data[i]+data[b+i])) {
            idx[pos++]=2*j*b+i;
        }
        cuts[j+1]=pos;
    }
    return pos;
}

// codes[arm] = bit for the marked rows, selector for first/second moment.
extern "C" void marked(Train train,int t,int n,int arms,int k,const int *codes,const double *data,
                       const int *cuts,const int *bits,const double *xy,int stride,
                       State *s,double *out) {
    const int release[2*limit]={};
    State old[limit];
    int K=2+3*k;
    for(int j=0;j<n;j++,t++,data+=2*b,out+=10*arms) {
        std::memcpy(old,s,arms*sizeof(State));
        train(t,1,arms,data,s->w,out,release);
        double lr=.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.);
        double bias=1./std::sqrt(1.-std::pow(.999,t+1));
        for(int i=0;i<arms;i++) {
            const int mask=codes[2*i],mode=codes[2*i+1];
            if(!mask) continue;
            const auto &pre=old[i];
            auto &post=s[i];
            double delta=0.;
            for(int l=cuts[j];l<cuts[j+1];l++) if(mask&bits[l]) {
                delta+=self(pre.w,k,xy[2*stride+l],xy[3*stride+l])-self(pre.w,k,xy[l],xy[stride+l]);
            }
            if(delta==0.) continue;
            delta/=b;
            double g=10.*(post.m[K]-.9*pre.m[K])+delta;
            if(mode&1) post.m[K]+=.1*delta;
            if(mode&2) post.v[K]=.999*pre.v[K]+.001*g*g;
            post.w[K]=out[10*i+K]=(1.-.001*lr)*pre.w[K]-lr*post.m[K]/(bias*std::sqrt(post.v[K])+1.e-8);
        }
    }
}
