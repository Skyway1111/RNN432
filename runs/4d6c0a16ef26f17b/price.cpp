#include "rules.hpp"
// Independent conditional task-hit integral. Sweep live gates and update all ten lines.
struct Rank {
    double a=-INF,b=-INF;
    int i=-1,j=-1;
    Rank(const double* x) {
        for(int k=0;k<9;k++) {
            if(x[k]>a) { b=a; j=i; a=x[k]; i=k; }
            else if(x[k]>b) { b=x[k]; j=k; }
        }
    }
};
inline double hit(const Line& f,int i,double lo,double hi) {
    if(lo>=hi) return 0;
    for(int j=0;j<C;j++) if(j!=i) {
        double b=f.b[i]-f.b[j],m=f.m[i]-f.m[j];
        if(m>0) lo=max(lo,-b/m);
        else if(m<0) hi=min(hi,-b/m);
        else if(b<0 || (b==0 && j<i)) return 0;
        if(lo>=hi) return 0;
    }
    return lo>=0?cdf(-lo)-cdf(-hi):cdf(hi)-cdf(lo);
}
inline double mass(const Rank& rank,const Line& f,double lo,double hi) {
    if(hi<=rank.b) return hit(f,rank.j,lo,hi);
    if(lo>=rank.a) return hit(f,rank.i,lo,hi);
    return hit(f,rank.j,lo,rank.b)+hit(f,9,max(lo,rank.b),min(hi,rank.a))
          +hit(f,rank.i,rank.a,hi);
}
struct Compiled { Rule r; Line line[6]; };
inline Rule choose(int id,const Net& w,const double* d,int det) {
    if(id==-1) {
        Rule r;
        r.n=1; r.side[0]={INF,0,ALL};
        return r;
    }
    if(id>=3 && id<=8) {
        constexpr int counts[]={0,2,3,5,7,9};
        return single(w,d,counts[id-3]);
    }
    Knots k(w,d);
    if(id==0) return split(k,best_cut(k));
    if(id==1 || id==2) return split(k,det,id==2);
    if(id==13) return trio(k,det);
    constexpr int n[]={1,2,3,6};
    assert(id>=9 && id<=12);
    return pack(k,Sorted(k),n[id-9]);
}
inline void prepare(Compiled& p,int id,const Net& w,const double* d,int det) {
    p.r=choose(id,w,d,det);
    for(int i=0;i<p.r.n;i++) p.line[i]=build(w,d,p.r.side[i]);
}
inline int apply(const Compiled& p,const Net& w,const double* d,double x) {
    const Side& s=p.r.at(x);
    return query(w,d,s,p.line[&s-p.r.side],x);
}
inline double area(const Rank& rank,const Compiled& p,const Net& w,const double* d) {
    double lo=-INF,prob=0;
    for(int b=0;b<p.r.n;b++) {
        const Side& side=p.r.side[b];
        double hi=side.hi;
        if(lo>=hi) continue;
        int n=0;
        struct Event {double z; int id;} ev[D];
        Line f=p.line[b];
        for(int bits=side.live;bits;bits&=bits-1) {
            int i=first(bits);
            double t=-d[i]/w.a[i];
            if((t<=lo)==(w.a[i]>0)) f.add(w,i,d[i],w.a[i]);
            if(t>lo && t<hi) {
                int j=n++;
                while(j && ev[j-1].z>t) {ev[j]=ev[j-1]; j--;}
                ev[j]={t,i};
            }
        }
        for(int j=0;j<n;j++) {
            auto [t,i]=ev[j];
            prob+=mass(rank,f,lo,t);
            double sign=w.a[i]>0?1.:-1.;
            f.add(w,i,sign*d[i],sign*w.a[i]);
            lo=t;
        }
        prob+=mass(rank,f,lo,hi);
        lo=hi;
    }
    return prob;
}
inline int stock(const Net& w,const double* d,double x) {
    double h[D],z[C]={};
    for(int i=0;i<D;i++) h[i]=relu(d[i]+w.a[i]*x);
    for(int j=0;j<C;j++) for(int i=0;i<D;i++) z[j]+=w.o[j][i]*h[i];
    return std::max_element(z,z+C)-z;
}
static void dense(int n,int k,const Net& w,const double* d,const double* x,double* out) {
    constexpr int B=32;
    assert(n%B==0);
    for(int r=0;r<n;r+=B) {
        alignas(64) double drive[D][B],y[D][B],top[B],id[B];
        for(int i=0;i<D;i++) for(int j=0;j<B;j++) drive[i][j]=d[D*(r+j)+i];
        for(int l=0;l<k;l++) {
            for(int i=0;i<D;i++) {
                #pragma omp simd
                for(int j=0;j<B;j++) y[i][j]=relu(drive[i][j]+w.a[i]*x[(r+j)*k+l]);
            }
            for(int c=0;c<C;c++) {
                alignas(64) double z[B]={};
                for(int i=0;i<D;i++) {
                    #pragma omp simd
                    for(int j=0;j<B;j++) z[j]+=w.o[c][i]*y[i][j];
                }
                #pragma omp simd
                for(int j=0;j<B;j++) if(c==0 || z[j]>top[j]) { top[j]=z[j]; id[j]=c; }
            }
            for(int j=0;j<B;j++) out[(r+j)*k+l]=id[j];
        }
    }
}
// op=0 setup+query, 1 hit integral, 2 save prepared, 3 query saved, 4 setup cost.
extern "C" void bench(int n,int id,int op,int k,int det,const Net& w,const double* d,
                      const double* x,double* out,Compiled* saved) {
    if(id==-2) { dense(n,k,w,d,x,out); return; }
    for(int r=0;r<n;r++,d+=D) {
        if(id==-1 && op==0) {
            for(int j=0;j<k;j++) *out++=stock(w,d,*x++);
            continue;
        }
        Compiled temp;
        Compiled& p=(op==2 || op==3)?saved[r]:temp;
        if(op!=3) prepare(p,id,w,d,det);
        if(op==1) {
            *out++=area(Rank(x),p,w,d);
            x+=10;
        } else if(op==4) {
            int cnt=0;
            for(int j=0;j<p.r.n;j++)
                cnt+=__builtin_popcount(p.r.side[j].on&~p.r.side[j].live);
            *out++=cnt;
        } else if(op!=2)
            for(int j=0;j<k;j++) *out++=apply(p,w,d,*x++);
    }
}
static_assert(sizeof(Compiled)<=1152);
