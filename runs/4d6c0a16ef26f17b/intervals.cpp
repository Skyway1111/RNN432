#include "suffix.hpp"

// All intervals are open up to a Gaussian-null set. Constant ties go to the first index.
struct Range {
    double l,h;
    Range intersect(Range t) const { return {max(l,t.l),min(h,t.h)}; }
    bool contains(double x) const { return l<x && x<=h; }
    void clip(double b,double m,bool ties) {
        if(m>0) l=max(l,-b/m);
        else if(m<0) h=min(h,-b/m);
        else if(b<0 || (!ties && b==0)) h=l;
    }
    double mass() const {
        if(l>=h) return 0;
        return l>=0 ? cdf(-l)-cdf(-h):cdf(h)-cdf(l);
    }
};
inline Range winner(Range r,const Line& f,int i) {
    for(int j=0;j<C && r.l<r.h;j++) if(j!=i)
        r.clip(f.b[i]-f.b[j],f.m[i]-f.m[j],i<j);
    return r;
}
struct Aff {
    double b=0,m=0;
    void add(double a,const Aff& v) { b+=a*v.b; m+=a*v.m; }
};
struct Error {
    // For each hidden coordinate true - forecast is between -minus and plus.
    Aff plus[D],minus[D];
    int bits=0;
    void omit(int j,double b,double m,int sign) {
        plus[j].b+=sign*b; plus[j].m+=sign*m;
        bits|=1<<j;
    }
    void carry(const Net& w,int i,double b,double m,int sign) {
        for(int j=0;j<D;j++) {
            double r=w.r[j][i];
            (r>0?plus[j]:minus[j]).add(std::abs(r),{sign*b,sign*m});
        }
        bits=ALL;
    }
};
struct Ranking {
    double max1=-INF,max2=-INF;
    int first=-1,second=-1,var;
    Ranking(const double* x,int j):var(j) {
        for(int i=0;i<C;i++) if(i!=j) {
            if(x[i]>max1) {max2=max1; second=first; max1=x[i]; first=i;}
            else if(x[i]>max2) {max2=x[i]; second=i;}
        }
    }
    double correct(Range r,int k) const {
        if(k==first) return r.intersect({max1,INF}).mass();
        if(k==second) return r.intersect({-INF,max2}).mass();
        if(k==var) return r.intersect({max2,max1}).mass();
        return 0;
    }
};
struct Spread {
    double v[D];
    Spread(const Net& w) {
        for(int i=0;i<D;i++) {
            double l=w.o[0][i],h=l;
            for(int j=1;j<C;j++) {l=min(l,w.o[j][i]);h=max(h,w.o[j][i]);}
            v[i]=h-l;
        }
    }
};
// Rank info is used solely to score the predictions. Never in a bound or decoder.
enum { MASS, UNION, MISS, ACT, EST, KEPT, LOOSE, UNRES, UNSOUND, SEGMENTS,
       CERTIFIED, PRED, TRUTH, BADFLAG, PIECES, MASK9, NFIELD };
static void compare(const Net& w,const Spread& spread,Range I,const Ranking& rank,double value,
                    const Line& pred,const Line& native,const Error& err,double* out) {
    const bool bad=err.bits!=0;
    double p=I.mass();
    out[MASS]+=p; out[UNION]+=bad*p; out[PIECES]++;
    if(I.contains(value)) out[BADFLAG]=bad;
    Aff common;
    for(int bits=err.bits;bits;bits&=bits-1) {
        int i=first(bits);
        common.add(spread.v[i],err.plus[i]);
        common.add(spread.v[i],err.minus[i]);
    }
    for(int c=0;c<C;c++) {
        Range x=winner(I,pred,c), t=winner(I,native,c);
        if(t.contains(value)) out[TRUTH]=c;
        out[ACT]+=rank.correct(t,c);
        if(x.l>=x.h) continue;
        if(x.contains(value)) out[PRED]=c;
        out[SEGMENTS]++;
        Range same=x.intersect(t);
        double xm=x.mass(), keep=same.mass();
        out[MISS]+=xm-keep;
        out[EST]+=rank.correct(x,c);
        out[KEPT]+=keep-rank.correct(same,c);
        Range weak=x, strong=x;
        if(bad) {
            for(int j=0;j<C;j++) if(j!=c) {
                double b=pred.b[c]-pred.b[j], m=pred.m[c]-pred.m[j];
                weak.clip(b-common.b,m-common.m,false);
                Aff harm;
                for(int bits=err.bits;bits;bits&=bits-1) {
                    int i=first(bits);
                    double gain=w.o[j][i]-w.o[c][i];
                    harm.add(std::abs(gain),gain>0?err.plus[i]:err.minus[i]);
                }
                strong.clip(b-harm.b,m-harm.m,false);
            }
            out[LOOSE]+=xm-weak.mass();
            out[UNRES]+=xm-strong.mass();
        }
        out[UNSOUND]+=strong.mass()-strong.intersect(t).mass();
        if(strong.contains(value)) out[CERTIFIED]=1;
    }
}
inline int mask(const Knots& k,double x) {
    int on=0;
    for(int i=0;i<D;i++) on|=((x>k.t[i])==bool(k.positive>>i&1))<<i;
    return on;
}
inline void gather(const Net& w,const Side& s,int actual,const double* b,const double* m,
                   Error& e,Line& f,Line& truth) {
    int use=(s.on&~s.live)|(actual&s.live);
    for(int i=0;i<D;i++) {
        int u=actual>>i&1,v=use>>i&1;
        if(u) truth.add(w,i,b[i],m[i]);
        if(v) f.add(w,i,b[i],m[i]);
        if(u!=v) e.omit(i,b[i],m[i],u-v);
    }
}
extern "C" void integrate(int n,int coord,const Net& w,const double* d,const double* raw,double* result) {
    Spread sp(w);
    for(int row=0;row<n;row++,d+=D,raw+=C,result+=NFIELD) {
        Knots k(w,d);
        Sorted order(k);
        Rule r=split(k,best_cut(k));
        Ranking rank(raw,coord);
        result[PRED]=result[TRUTH]=-1;
        for(int gap=0;gap<=D;gap++) {
            Range I={gap?k.t[order.idx[gap-1]]:-INF,gap<D?k.t[order.idx[gap]]:INF};
            if(I.l>=I.h) continue;
            double v=midpoint(I.l,I.h);
            int active=mask(k,v);
            if(coord==9) {
                Error e;
                Line p,t;
                gather(w,r.at(v),active,d,w.a,e,p,t);
                compare(w,sp,I,rank,raw[9],p,t,e,result);
                continue;
            }
            // Integrate input nine holding the tenth fixed. The policy uses h8 only.
            Strip strip(r,k,v);
            double b[D],m[D],tb[D],tm[D];
            project(w,strip.on,d,b,m);
            project(w,active,d,tb,tm);
            int det;
            Rule second=fixed(w,b,m,strip.lo,strip.hi,det);
            Error inherited;
            for(int bits=active^strip.on;bits;bits&=bits-1) {
                int j=first(bits);
                inherited.carry(w,j,d[j],w.a[j],(active>>j&1)?1:-1);
            }
            if(inherited.bits) result[MASK9]+=I.mass();
            double cuts[2*D+2]={I.l,I.h};
            int count=2;
            auto add=[&](double a,double z) {
                if(z==0) return;
                double x=-a/z;
                if(x>I.l && x<I.h) cuts[count++]=x;
            };
            for(int j=0;j<D;j++) {
                b[j]+=w.a[j]*raw[9]; tb[j]+=w.a[j]*raw[9];
                add(b[j],m[j]); add(tb[j],tm[j]);
            }
            std::sort(cuts,cuts+count);
            for(int g=1;g<count;g++) {
                Range J={cuts[g-1],cuts[g]};
                if(J.l>=J.h) continue;
                double x=midpoint(J.l,J.h);
                int high=(b[det]+m[det]*x>0)==(w.a[det]>0);
                const Side& s=second.side[high];
                Error e=inherited;
                Line p,t;
                for(int j=0;j<D;j++) {
                    int truebit=(tb[j]+tm[j]*x>0), approxbit=(b[j]+m[j]*x>0);
                    int use=(s.live>>j&1)?approxbit:(s.on>>j&1);
                    if(truebit) t.add(w,j,tb[j],tm[j]);
                    if(use) p.add(w,j,b[j],m[j]);
                    if(use!=approxbit) e.omit(j,b[j],m[j],approxbit-use);
                }
                compare(w,sp,J,rank,raw[8],p,t,e,result);
            }
        }
    }
}
