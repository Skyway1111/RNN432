// Independent physical calculation. Prefix states are shared across final x bands.
#include <algorithm>
#include <cmath>

namespace {
constexpr int D=16,N=10,B=64;
struct Net {double a[D],r[D][D],o[N][D];};
struct Context {double value[3],idx[3];};
using States=double[D][B];
inline void step(const Net &w,const States &prev,const double *x,States &out){
    for(int i=0;i<D;++i){
        for(int b=0;b<B;++b)out[i][b]=w.a[i]*x[b];
        for(int j=0;j<D;++j){
            double t=w.r[i][j];
            for(int b=0;b<B;++b)out[i][b]+=t*prev[j][b];
        }
        for(int b=0;b<B;++b)out[i][b]=std::max(0.,out[i][b]);
    }
}
inline double cdf(double z){return .5*std::erfc(-.7071067811865475244*z);}
}

extern "C" void hits(const Net *w,int n,int nb,const double *x,unsigned char *p){
    for(int offset=0;offset<n;offset+=B){
        alignas(64) States h[2];
        for(int i=0;i<D;++i)for(int b=0;b<B;++b)h[0][i][b]=std::max(0.,w->a[i]*x[offset+b]);
        for(int t=1;t<9;++t)step(*w,h[(t-1)&1],x+offset+t*n,h[t&1]);
        for(int k=0;k<nb;++k){
            step(*w,h[0],x+offset+(9+k)*n,h[1]);
            alignas(64) double best[B]={};
            auto y=p+offset+k*n;
            for(int j=0;j<N;++j){
                alignas(64) double s[B]={};
                for(int i=0;i<D;++i)for(int b=0;b<B;++b)s[b]+=w->o[j][i]*h[1][i][b];
                for(int b=0;b<B;++b)if(!j || s[b]>best[b]){best[b]=s[b];y[b]=j;}
            }
        }
    }
}

// Sweep a realized independent audit prefix. Increment scores and derivatives at each knot.
extern "C" void intervals(const Net *w,int n,int m,const Context *ct,const double *x,double *p){
    for(int r=0;r<n;++r){
        double h[D]={},z[D];
        for(int t=0;t<9;++t){
            for(int i=0;i<D;++i){
                double a=x[9*r+t]*w->a[i];
                for(int j=0;j<D;++j)a+=w->r[i][j]*h[j];
                z[i]=std::max(0.,a);
            }
            std::copy_n(z,D,h);
        }
        const auto &c=ct[r/m];
        double knot[D+2],b[N]={},g[N]={};
        knot[D]=c.value[1];knot[D+1]=c.value[0];
        int idx[D+2];
        for(int i=0;i<D;++i){
            z[i]=0.;
            for(int j=0;j<D;++j)z[i]+=w->r[i][j]*h[j];
            knot[i]=w->a[i]?-z[i]/w->a[i]:40.;
            if(w->a[i]<0 || (w->a[i]==0 && z[i]>0))for(int j=0;j<N;++j){
                b[j]+=w->o[j][i]*z[i];g[j]+=w->o[j][i]*w->a[i];
            }
        }
        for(int i=0;i<D+2;++i)idx[i]=i;
        std::sort(idx,idx+D+2,[&](int i,int j){return knot[i]<knot[j];});
        double lo=-40.,mass=0.;
        int y=int(c.idx[1]);
        for(int k=0;k<=D+2;++k){
            int i=k<D+2?idx[k]:-1;
            double hi=i<0?40.:std::clamp(knot[i],-40.,40.),l=lo,u=hi;
            for(int j=0;j<N && u>l;++j)if(j!=y){
                double a=g[j]-g[y],v=b[y]-b[j];
                if(a>0)u=std::min(u,v/a);
                else if(a<0)l=std::max(l,v/a);
                else if(v<0 || (v==0 && j<y))u=l;
            }
            if(u>l)mass+=cdf(u)-cdf(l);
            if(i<0)break;
            if(i==D)y=9;
            else if(i==D+1)y=int(c.idx[0]);
            else if(w->a[i]!=0)for(int j=0;j<N;++j){
                double a=w->o[j][i]*(w->a[i]>0?1:-1);
                b[j]+=a*z[i];g[j]+=a*w->a[i];
            }
            lo=hi;
        }
        p[r]=mass;
    }
}
