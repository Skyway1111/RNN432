// One-dimensional margins of all ten scores as a leading input arrives.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
using V = __m512;
using std::min;
using std::max;
constexpr int NMAX=192;
constexpr int SETUP=2048, GEOM=720, FIELDS=10;
struct Cell {
    double x[10], i,j,k,unused[3],z,high,w[3],den;
};
struct Net {
    V a,R[16],O[16],first[2]{};
    Net(const double *p) {
        for(int i=0;i<16;i++){
            a[i]=p[i];
            for(int j=0;j<16;j++){
                R[j][i]=p[16+i*16+j];
                O[j][i]=i<10?p[272+i*16+j]:0;
            }
        }
        for(int j=0;j<16;j++) first[a[j]>0]+=a[j]*R[j];
    }
};
struct Overflow{};
struct Work {
    int used=0, extra=0, roots=0, pieces=0, active=0;
    inline void reserve(int cost, int limit) const { if(used+cost>limit) throw Overflow{}; }
    template<int N,int K=1> inline void charge(unsigned mask){
        int n=__builtin_popcount(mask);
        active+=n;
        used+=16+K*N*n;
        extra+=K*N*(16-n);
    }
};
struct KnotList {
    V g[NMAX];
    float x[NMAX+1];
    int n;
};
inline int pop(unsigned &mask){ int j=__builtin_ctz(mask); mask&=mask-1; return j; }
inline unsigned positive(V x) { return _mm512_cmp_ps_mask(x,V{},_CMP_GT_OQ); }
inline V lane(V x,int j){ return _mm512_permutexvar_ps(_mm512_set1_epi32(j),x); }
inline V dense(const V *m, V h) {
    V a=m[0]*h[0],b=m[1]*h[1],c=m[2]*h[2],d=m[3]*h[3];
    #pragma GCC unroll 3
    for(int j=4;j<16;j+=4) {
        a+=m[j]*h[j]; b+=m[j+1]*h[j+1]; c+=m[j+2]*h[j+2]; d+=m[j+3]*h[j+3];
    }
    return (a+b)+(c+d);
}
inline V project(const V *m,V z,unsigned mask){
#ifdef DENSE
    return dense(m,_mm512_maskz_mov_ps(mask,z));
#else
    V y{};
    while(mask) { int j=pop(mask); y+=z[j]*m[j]; }
    return y;
#endif
}
struct Gauss {
    double t[161][6];
    Gauss(){
        for(int i=0;i<=160;i++){
            double z=(i-80)/16.,v=.39894228040143268*std::exp(-.5*z*z);
            auto& q=t[i];
            q[0]=.5*std::erfc(-.70710678118654752*z);
            q[1]=v;
            for(int j=1;j<=4;j++) q[j+1]=(-z*q[j]-(j-1)*q[j-1]/j)/(j+1);
        }
    }
} const law;
inline double cdf(float x){
    if(std::abs(x)>5) return .5*std::erfc(-.70710678118654752*double(x));
    int j=_mm_cvtss_si32(_mm_set_ss(x*16));
    const auto& a=law.t[80+j];
    double d=x-j/16.;
    return a[0]+d*(a[1]+d*(a[2]+d*(a[3]+d*(a[4]+d*a[5]))));
}
struct Window {
    float lo=0, hi=0;
    double total=0;
    inline void finish(Work &cost){
        if(lo<hi){ total+=cdf(hi)-cdf(lo); cost.used+=21; }
    }
    inline void add(float a, float b, Work &cost){
        if(a>=b)return;
        if(a!=hi){finish(cost);lo=a;}
        hi=b;
    }
};
struct Line {
    const Net& w;
    const Cell& row;
    Work& cost;
    const int limit;
    int k=int(row.k),i=int(row.i),j=int(row.j);
    float u=row.x[k],h=row.high;
    Window mass[3]{};

    inline V prefix(){
        cost.reserve(32+288*(k-1),limit);
        V z=w.first[row.x[0]>0]*float(row.x[0])+w.a*float(row.x[1]);
        cost.used+=32;
        for(int t=2;t<=k;t++) {
            auto mask=positive(z);
            cost.charge<16>(mask);
            cost.used+=16;
            z=project(w.R,z,mask)+w.a*float(row.x[t]);
        }
        return z;
    }
    template<int N> inline void layer(V& start,V& slope,const V *m,KnotList& in,KnotList& out){
        V z=start,d=slope;
        unsigned open=positive(z)|(_mm512_cmp_ps_mask(z,V{},_CMP_EQ_OQ)&positive(d));
        cost.reserve(16+32*N,limit);
        cost.charge<N,2>(open);
        start=project(m,z,open); slope=project(m,d,open);
        int count=0;
        float l=u;
        for(int p=0;p<=in.n;p++){
            float r=in.x[p];
            V last=z+(r-l)*d;
            unsigned cross=(positive(z)^positive(last))&_mm512_cmp_ps_mask(last,V{},_CMP_NEQ_OQ)&_mm512_cmp_ps_mask(z,V{},_CMP_NEQ_OQ);
            int n=__builtin_popcount(cross);
            if(count+n>=NMAX)throw Overflow{};
            cost.reserve(33+n*(N+5)+(n*(n-1))/2,limit);
            cost.used+=33+n*(N+5);
            cost.roots+=n;
            int ids[16];
            int first=count;
            while(cross){
                int g=pop(cross);
                float x=l-z[g]/d[g];
                int q=count++;
                while(q>first && x<out.x[q-1]){
                    out.x[q]=out.x[q-1];ids[q-first]=ids[q-first-1];q--;cost.used++;
                }
                ids[q-first]=g;out.x[q]=x;
            }
            for(int q=first;q<count;q++){
                int g=ids[q-first];
                out.g[q]=std::abs(d[g])*m[g];
            }
            if(p==in.n) break;
            V change=in.g[p];
            unsigned exact=_mm512_cmp_ps_mask(last,V{},_CMP_EQ_OQ);
            V d1=d+change;
            if(exact){
                V diff=_mm512_max_ps(d1,V{})-_mm512_min_ps(d,V{});
                change=_mm512_mask_mov_ps(change,exact,diff);
            }
            unsigned use=(positive(last)|exact)&_mm512_cmp_ps_mask(change,V{},_CMP_NEQ_OQ);
            cost.reserve(32+16*N+(exact?48:0),limit);
            cost.charge<N>(use);
            cost.used+=16+(exact?48:0);
            out.g[count]=project(m,change,use);
            out.x[count++]=r;
            z=last; d=d1; l=r;
        }
        out.n=count;
        out.x[count]=h;
    }
    inline unsigned defeats(V z,int q){
        V y=lane(z,q);
        return (_mm512_cmp_ps_mask(z,y,_CMP_GT_OQ)|(_mm512_cmp_ps_mask(z,y,_CMP_EQ_OQ)&((1u<<q)-1)))&1023;
    }
    inline void interval(float L,float R,V v,V t,int& band){
        int labels[3]{j,k,i};
        float cut[4]{u,float(row.x[j]),float(row.x[i]),h};
        cost.pieces++;
        while(band<3){
            float a=max(L,cut[band]),b=min(R,cut[band+1]);
            cost.used+=24;
            if(a<b){
                int q=labels[band];
                unsigned x=defeats(v,q),y=defeats(t,q);
                if(!(x&y)){
                    unsigned bad=x|y;
                    cost.used+=7*__builtin_popcount(bad);
                    while(bad){
                        int g=pop(bad);
                        float d=v[g]-v[q];
                        float root=L+(R-L)*d/(d+(t[q]-t[g]));
                        if(x>>g&1)a=max(a,root);
                        else b=min(b,root);
                    }
                    mass[band].add(a,b,cost);
                }
            }
            if(R<cut[band+1])break;
            ++band;
        }
    }
    inline void finish(){ for(auto& m:mass)m.finish(cost); }
    void exact(KnotList *lists){
        V z=prefix(),s=w.a;
        lists[0].n=0;lists[0].x[0]=h;
        int a=0;
        for(int t=k;t<9;t++){
            layer<16>(z,s,w.R,lists[a],lists[a^1]);
            cost.reserve(16,limit);cost.used+=16;
            z+=w.a*float(row.x[t+1]);
            a^=1;
        }
        auto& out=lists[a^1];
        layer<10>(z,s,w.O,lists[a],out);
        cost.reserve(150*(out.n+3)+80,limit);
        int band=0;
        float l=u;
        for(int p=0;p<=out.n;p++){
            float r=out.x[p];
            V t=z+(r-l)*s;
            cost.used+=11;
            interval(l,r,z,t,band);
            if(p<out.n){s+=out.g[p];cost.used+=10;}
            z=t;l=r;
        }
        finish();
    }
};
using Clock=std::chrono::steady_clock;
} // namespace

extern "C" uint64_t calculate(const double *w, int len,const Cell *tab,int n,int cap,int mode,double *output,double *raw){
    auto start=Clock::now();
    KnotList lists[2];
    for(int b=0;b<len;b++){
        Net net(w+432*b);
        Work cost;
        cost.used=SETUP+n*GEOM;
        double num=0.,den=0.;
        int p=0,partial=0;
        for(;p<n;p++){
            const auto& c=tab[p];
            int prior=cost.used;
            Line line{net,c,cost,cap};
            try{ line.exact(lists); }
            catch(Overflow&){partial=cost.used-prior;break;}
            for(int q=0;q<3;q++){
                double g=line.mass[q].total/c.z;
                num+=c.w[q]*g;
                if(raw)raw[4*(b*n+p)+q]=g;
            }
            den+=c.den;
            if(raw)raw[4*(b*n+p)+3]=cost.used-prior;
        }
        if(cost.used>cap)__builtin_trap();
        double d[FIELDS]={den>0?std::clamp(num/den,0.,1.):.1,double(cost.used),double(p),
                          double(cost.extra),double(cost.roots),double(cost.pieces),double(cost.active),
                          double(partial),num,den};
        std::memcpy(output+FIELDS*b,d,sizeof(d));
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
