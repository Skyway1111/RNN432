// Conditional maps. A side has one affine readout plus its live ReLUs.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

using std::min, std::max;
constexpr int D=16, C=10, ALL=(1<<D)-1;
constexpr double INF=std::numeric_limits<double>::infinity();
using Mass = int64_t;
constexpr Mass UNIT=Mass(1)<<50;
struct Net { double a[D], r[D][D], o[C][D]; };
inline double cdf(double x) { return .5*std::erfc(-x*M_SQRT1_2); }
inline int first(int bits) { return __builtin_ctz(unsigned(bits)); }
inline double relu(double x) { return max(x,0.); }
struct Knots {
    double t[D], q[D];
    Mass v[D];
    int positive=0;
    Knots(const Net& w,const double* b) {
        for (int i=0;i<D;i++) {
            t[i]=-b[i]/w.a[i];
            q[i]=cdf(t[i]);
            v[i]=Mass(std::round(q[i]*UNIT));
            positive|=(w.a[i]>0)<<i;
        }
    }
    int runner(int omit) const {
        int out=-1;
        for(int i=0;i<D;i++) if(i!=omit && (out==-1 || std::abs(t[i])<std::abs(t[out]))) out=i;
        return out;
    }
};
struct Side { double hi; int on, live; };
struct Rule {
    int n=0;
    Side side[6];
    const Side& at(double x) const {
        int i=0;
        while(i+1<n && x>side[i].hi) i++;
        return side[i];
    }
};
struct Top2 {
    Mass a=0,b=0;
    void add(Mass p) { b=max(b,min(a,p)); a=max(a,p); }
};
// Round only selection costs, not evaluation or probability. First index wins ties.
inline int best_cut(const Knots& k) {
    Mass best=UNIT*D;
    int at=0;
    for(int i=0;i<D;i++) {
        Mass t=k.v[i], cost=0;
        Top2 left,right;
        for(Mass q:k.v) {
            Mass p=q<t?min(q,t-q):min(q-t,UNIT-q);
            (q<t?left:right).add(p);
            cost+=p;
        }
        cost-=left.a+left.b+right.a+right.b;
        if(cost<best) {best=cost; at=i;}
    }
    return at;
}
inline int most(const Mass* d,int count) {
    int bits=0;
    for(int j=0;j<count;j++) {
        int a=first(ALL^bits);
        for(int i=a+1;i<D;i++) if(!(bits>>i&1) && d[i]>d[a]) a=i;
        bits|=1<<a;
    }
    return bits;
}
inline Side median(const Knots& k,Mass l,Mass h,double hi,int count,int shared=0) {
    int above=0;
    Mass d[D];
    for(int i=0;i<D;i++) {
        above|=(2*k.v[i]<l+h)<<i;
        d[i]=max(Mass(0),min(k.v[i]-l,h-k.v[i]));
    }
    int live=shared?shared:most(d,count);
    return {hi,ALL^(above^k.positive),live};
}
inline Rule split(const Knots& k,int cut,bool shared=false) {
    Rule out;
    int live=0;
    Mass c=k.v[cut];
    if(shared) {
        Mass d[D];
        for(int i=0;i<D;i++) d[i]=min({k.v[i],UNIT-k.v[i],std::abs(k.v[i]-c)});
        live=most(d,2);
    }
    out.n=2;
    out.side[0]=median(k,0,c,k.t[cut],2,live);
    out.side[1]=median(k,c,UNIT,INF,2,live);
    return out;
}
inline Rule trio(const Knots& k,int i) {
    int j=k.runner(i);
    if(k.t[i]>k.t[j]) std::swap(i,j);
    Rule out;
    out.n=3;
    out.side[0]=median(k,0,k.v[i],k.t[i],1);
    out.side[1]=median(k,k.v[i],k.v[j],k.t[j],1);
    out.side[2]=median(k,k.v[j],UNIT,INF,1);
    return out;
}
// A single mask needs no Gaussian CDF, only absolute threshold order.
inline Rule single(const Net& w,const double* d,int live) {
    Rule out;
    int mask=0, on=0;
    double dist[D];
    for(int i=0;i<D;i++) { dist[i]=std::abs(d[i]/w.a[i]); on|=(d[i]>0)<<i; }
    for(int j=0;j<live;j++) {
        int a=first(ALL^mask);
        for(int i=a+1;i<D;i++) if(!(mask>>i&1) && dist[i]<dist[a]) a=i;
        mask|=1<<a;
    }
    out.n=1;
    out.side[0]={INF,on,mask};
    return out;
}
struct Sorted {
    int idx[D];
    Mass edge[D+2];
    Sorted(const Knots& k) {
        for(int i=0;i<D;i++) {
            int j=i;
            while(j && k.t[i]<k.t[idx[j-1]]) { idx[j]=idx[j-1]; j--; }
            idx[j]=i;
        }
        edge[0]=0;
        for(int i=0;i<D;i++) edge[i+1]=k.v[idx[i]];
        edge[D+1]=UNIT;
    }
};
// Each contiguous window of g gaps needs g-1 live gates.
// DP selects n non-overlapping windows at fixed n*g=6.
inline Rule pack(const Knots& k,const Sorted& s,int n) {
    const int g=6/n;
    Mass val[7][D+2]={};
    int take[7][D+2]={}, start[6];
    for(int m=1;m<=n;m++) for(int j=g*m;j<=D+1;j++) {
        Mass v=val[m-1][j-g]+s.edge[j]-s.edge[j-g];
        if(j==g*m || v>val[m][j-1]) { val[m][j]=v; take[m][j]=j-g; }
        else { val[m][j]=val[m][j-1]; take[m][j]=take[m][j-1]; }
    }
    for(int m=n,j=D+1;m>0;m--) j=start[m-1]=take[m][j];
    Rule out;
    out.n=n;
    for(int b=0;b<n;b++) {
        int above=0, live=0, l=start[b], h=l+g-1;
        for(int i=0;i<l;i++) above|=1<<s.idx[i];
        for(int i=l;i<h;i++) live|=1<<s.idx[i];
        double hi=b+1==n ? INF : .5*(k.t[s.idx[h]]+k.t[s.idx[start[b+1]-1]]);
        out.side[b]={hi,ALL^(above^k.positive),live};
    }
    return out;
}
struct Line {
    double b[C]={}, m[C]={};
    void add(const Net& w,int i,double u,double v) {
        for(int j=0;j<C;j++) { b[j]+=w.o[j][i]*u; m[j]+=w.o[j][i]*v; }
    }
    int argmax(double x) const {
        int a=0;
        double z=b[0]+m[0]*x;
        for(int j=1;j<C;j++) {
            double y=b[j]+m[j]*x;
            if(y>z) { z=y; a=j; }
        }
        return a;
    }
};
inline Line build(const Net& w,const double* d,const Side& side) {
    Line line;
    for(int bits=side.on&~side.live;bits;bits&=bits-1) {
        int i=first(bits);
        line.add(w,i,d[i],w.a[i]);
    }
    return line;
}
inline int query(const Net& w,const double* d,const Side& side,const Line& line,double x) {
    double z[C];
    for(int j=0;j<C;j++) z[j]=line.b[j]+x*line.m[j];
    for(int bits=side.live;bits;bits&=bits-1) {
        int i=first(bits);
        double raw=relu(d[i]+w.a[i]*x);
        for(int j=0;j<C;j++) z[j]+=w.o[j][i]*raw;
    }
    return std::max_element(z,z+C)-z;
}
inline int forecast(const Net& w,const double* d,const Rule& r,double x) {
    const Side& s=r.at(x);
    return query(w,d,s,build(w,d,s),x);
}
struct Risk { double count=0, any=0; int flag=0; };
inline Risk risk(const Knots& k,const Rule& r,double x) {
    Risk z;
    double lo=0, lower=-INF;
    for(int j=0;j<r.n;j++) {
        const Side& s=r.side[j];
        double hi=cdf(s.hi), l=lo, h=hi;
        bool test=x>lower && x<=s.hi;
        for(int bits=ALL^s.live;bits;bits&=bits-1) {
            int i=first(bits);
            bool wants_high=!((s.on^k.positive)>>i&1);
            if(wants_high) { l=max(l,k.q[i]); z.count+=min(hi,max(lo,k.q[i]))-lo; }
            else { h=min(h,k.q[i]); z.count+=hi-max(lo,min(hi,k.q[i])); }
            z.flag|=test && ((x>k.t[i])!=wants_high);
        }
        z.any+=hi-lo-max(0.,h-l);
        lo=hi;
        lower=s.hi;
    }
    return z;
}
