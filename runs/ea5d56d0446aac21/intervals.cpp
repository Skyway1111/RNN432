// Last Gaussian input. Sweep ReLU knots, then follow the upper envelope of the lines.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
using std::clamp;
using std::min;
using std::max;
constexpr int D=16, N=10, MAX=1024;
constexpr double LIM=10.;
constexpr double ZERO=-LIM;
constexpr double SQ=.7071067811865475244;
double cdf(double x) { return .5*std::erfc(-SQ*x); }
double mass(double l, double r) { return l>0 ? cdf(-l)-cdf(-r) : cdf(r)-cdf(l); }

struct Env {
    int n=0, id[MAX];
    double edge[MAX];
    void put(double r,int y) {
        if (r<=(n ? edge[n-1] : ZERO)) return;
        if (n && id[n-1]==y) edge[n-1]=r;
        else {assert(n<MAX); edge[n]=r; id[n++]=y;}
    }
    int contains(int y) const { for(int j=0;j<n;++j) if(id[j]==y) return 1; return 0; }
};

struct Curve {
    const double *a, *o, *r;
    int d,n;
};
struct Row {
    int a,b,last;
    double s,m,offset;
    double q(int i) const {return (i==a)-(i==b);}
    double factor(int band) const {return .5*(band-1+offset);}
    int label(int band) const {return band==0 ? b : band==1 ? last : a;}
};
struct Lines {
    double r[N], a[N];
    int n;
    const double* only;
    template<class F>
    void winners(double l,double h,int omit,F add) const {
        // With one active unit the ranking is constant, including arbitrarily near its knot.
        if(only) {
            int best=omit==0 ? 1 : 0;
            for(int j=0;j<n;j++) if(j!=omit && only[j]>only[best]) best=j;
            add(l,h,best);
            return;
        }
        int cur=-1;
        double b=-std::numeric_limits<double>::infinity();
        for(int j=0;j<n;j++) if(j!=omit) {
            double val=r[j]+l*a[j];
            if(val>b || (val==b && a[j]>a[cur])) { b=val;cur=j; }
        }
        while(l<h) {
            double end=h;
            int next=-1;
            for(int j=0;j<n;j++) if(j!=omit && a[j]>a[cur]) {
                double c=(r[cur]-r[j])/(a[j]-a[cur]);
                if(c<end) {end=c;next=j;}
            }
            if(end>l) {add(l,end,cur); l=end;}
            if(next<0) break;
            cur=next;
        }
    }
};

template<class F>
void gates(Curve w, Curve src, bool tangent, F process) {
    double knots[D+1];
    int k=0;
    for(int i=0;i<src.d;i++) if(src.a[i]!=0) {
        double c=-src.r[i]/src.a[i];
        if(c>ZERO && c<LIM) {
            int j=k++;
            while(j && knots[j-1]>c) {knots[j]=knots[j-1]; --j;}
            knots[j]=c;
        }
    }
    knots[k++]=LIM;
    double l=ZERO;
    for(int g=0;g<k;g++) {
        double h=knots[g], x=.5*(l+h);
        if(h<=l) continue;
        Lines z{{},{},w.n,nullptr};
        int active=0;
        for(int i=0;i<w.d;i++) if(src.r[i]+src.a[i]*x>0) {
            const double *o=w.o+i*w.n, *p=src.o+i*w.n;
            if(!tangent) z.only=++active==1 ? o : nullptr;
            if(!tangent) for(int j=0;j<w.n;j++) {
                z.r[j]+=w.r[i]*o[j]; z.a[j]+=w.a[i]*o[j];
            }
            else for(int j=0;j<w.n;j++) {
                z.r[j]+=w.r[i]*p[j]+src.r[i]*(o[j]-p[j]);
                z.a[j]+=w.a[i]*p[j]+src.a[i]*(o[j]-p[j]);
            }
        }
        process(l,h,z);
        l=h;
    }
}

void sweep(Env& e, Curve w, Curve old, int mode, Env* top=nullptr, const Env* restrict2=nullptr) {
    int p=0;
    gates(w,mode==2 ? old : w,mode==2,[&](double l,double h,const Lines& z) {
        if(restrict2) {
            while(l<h) {
                int i=restrict2->id[p]/N, j=restrict2->id[p]%N;
                double r=min(h,restrict2->edge[p]);
                double b=z.r[i]-z.r[j], a=z.a[i]-z.a[j];
                if(z.only) e.put(r,z.only[i]==z.only[j] ? min(i,j) : z.only[i]>z.only[j] ? i : j);
                else if(a==0) e.put(r,b==0 ? min(i,j) : b>0 ? i : j);
                else {
                    double c=clamp(-b/a,l,r);
                    e.put(c,a>0 ? j : i);
                    e.put(r,a>0 ? i : j);
                }
                l=r;
                p+=(r==restrict2->edge[p]);
            }
        }
        else z.winners(l,h,-1,[&](double u,double v,int i){
            e.put(v,i);
            if(top) z.winners(u,v,i,[&](double,double y,int j){top->put(y,i*N+j);});
        });
    });
    assert(e.n && e.edge[e.n-1]==LIM);
}

// Walk adjacent intrusions. Only assign an old winner's territory once.
void cap(Env& e, const Env& base, Curve old, Curve w, const double* pre, const Row& row, double* part) {
    double shifts[MAX+1]={};
    for(int t=1;t<base.n;t++) {
        int i=base.id[t-1], j=base.id[t];
        double c=base.edge[t-1], s=0, u[4]={};
        for(int k=0;k<w.d;k++) {
            double h=old.r[k]+c*old.a[k];
            // At the edge of a dead interval take the slope from its active side.
            if(old.a[k]!=0 && c==-old.r[k]/old.a[k]) h=0;
            else if(h<=0) continue;
            double a=old.o[k*w.n+i]-old.o[k*w.n+j];
            double b=w.o[k*w.n+i]-w.o[k*w.n+j];
            s-=a*old.a[k];
            u[0]+=a*pre[k];
            u[1]+=a*(w.r[k]-old.r[k]-pre[k]);
            u[2]+=a*(w.a[k]-old.a[k])*c;
            u[3]+=(b-a)*h;
        }
        if(s<=1.e-13) {part[8]++; continue;}
        double psi=std::exp(-.5*c*c)*.398942280401432678/s;
        int band=(c>row.s)+(c>row.m), label=row.label(band);
        double g=row.factor(band)*(row.q(i)-row.q(j));
        for(int a=0;a<4;a++) {
            part[a]+=psi*g*u[a];
            part[4+a]+=psi*((i==label)-(j==label))*u[a];
            shifts[t]+=u[a]/s;
        }
        part[9]+=std::abs(g*psi*(u[0]+u[1]+u[2]+u[3]));
    }
    for(int j=0;j<base.n;j++) {
        double l=j ? base.edge[j-1] : ZERO, r=base.edge[j];
        double a=clamp(l+shifts[j],l,r), b=clamp(r+shifts[j+1],l,r);
        if(a>b) a=b=clamp(.5*(l+r),b,a);
        if(j) e.put(a,base.id[j-1]);
        e.put(b,base.id[j]);
        if(j+1<base.n) e.put(r,base.id[j+1]);
    }
    assert(e.n && e.edge[e.n-1]==LIM);
}

// G, accuracy, then ordered change masses and exact intersections. Named in study.py.
void compare(double* out, const Row& row, const Env& base, const Env& pred, const Env& real, const Env& top, bool onlyab) {
    int a=0,b=0,t=0,c=0;
    double u=ZERO;
    while(u<LIM) {
        int band=(u>=row.s)+(u>=row.m), label=row.label(band);
        double r=min(min(base.edge[a],pred.edge[b]),min(real.edge[t],top.edge[c]));
        if(band<2) r=min(r,band==0?row.s:row.m);
        int i=base.id[a], j=pred.id[b], k=real.id[t];
        if(onlyab && !(row.q(i) && row.q(j))) j=i;
        if(i!=k || i!=j) {
            double m=mass(u,r);
            bool win=j==label, lost=i==label, wrong=!lost && !win;
            bool match=j==k;
            if(i!=j) {
                double g=m*row.factor(band)*(row.q(j)-row.q(i));
                bool ab=row.q(i) && row.q(j);
                bool outside=(!row.q(i) && i!=row.last) || (!row.q(j) && j!=row.last);
                bool not2=top.id[c]%N!=j, absent=!base.contains(j);
                out[0]+=g; out[1]+=m*(win-lost);
                out[2]+=m; out[3]+=m*match;
                out[4]+=m*wrong; out[5]+=m*(wrong && match);
                out[6]+=m*win; out[7]+=m*(win && match);
                out[8]+=m*lost; out[9]+=m*(lost && match);
                out[10]+=m*not2; out[11]+=m*(not2 && match);
                out[12]+=m*absent; out[13]+=m*(absent && match);
                out[14]+=m*outside; out[15]+=m*(outside && match);
                out[16]+=m*ab; out[17]+=m*(ab && match);
                out[18+(ab?0:outside?2:1)]+=g;
                out[21]+=std::abs(g);
                out[22+(ab?0:outside?2:1)]+=std::abs(g);
                out[25+band]+=m;
                out[28+band]+=m*match;
                out[31]+=m*(i!=k);
                out[32]+=m*(outside && wrong);
                out[33]+=m*(outside && wrong && match);
                out[34]+=m*(win && !lost && !row.q(i) && i!=row.last);
                out[35]+=m*(!win && lost && !row.q(j) && j!=row.last);
            }
        }
        a+=(r==base.edge[a]); b+=(r==pred.edge[b]); t+=(r==real.edge[t]); c+=(r==top.edge[c]);
        assert(r>u); u=r;
    }
}

double level(const Env& e,const Row& p) {
    double u=ZERO,val=0;
    for(int j=0;j<e.n;j++) {
        double r=e.edge[j];
        if(p.q(e.id[j])) {
            // Total mass under a^/b^ projection, integrate its three constant label factors.
            double f=p.offset*mass(u,r);
            if(r>p.m) f+=mass(max(u,p.m),r);
            if(u<p.s) f-=mass(u,min(r,p.s));
            val+=.5*p.q(e.id[j])*f;
        }
        u=r;
    }
    return val;
}

extern "C" void integrate(int d,int n,int m,int count,const double* labels,const double* w,const double* drives,
                          const int* mode,const double* prefix,double* output,double* parts,int cal) {
    assert(d<=D && n<=N && n>=3);
    for(int b=0;b<m;b++) {
        auto view=[&](int k) {
            auto p=w+k*d*(n+1);
            return Curve{p,p+d,drives+(k*m+b)*d,d,n};
        };
        const auto l=labels+5*b;
        Row row{int(l[0]),int(l[1]),n-1,l[2],l[3],l[4]};
        if(cal) {
            for(int k=0;k<count;k++) {
                Env e;
                sweep(e,view(k),view(0),0);
                output[k*m+b]=level(e,row);
            }
            continue;
        }
        Env base,real,top;
        auto old=view(0);
        sweep(base,old,old,0,&top);
        sweep(real,view(1),old,0);
        for(int k=1;k<count;k++) {
            auto dst=output+36*((k-1)*m+b);
            if(k==1) {compare(dst,row,base,real,real,top,false); continue;}
            Env pred;
            if(mode[k]==3) cap(pred,base,old,view(k),prefix+(k*m+b)*d,row,parts+10*((k-1)*m+b));
            else sweep(pred,view(k),old,mode[k],nullptr,mode[k]==4?&top:nullptr);
            compare(dst,row,base,pred,real,top,mode[k]==5);
        }
    }
}
extern "C" void inspect(int d,int n,const double* w,const double* a,int mode,const double* p,double* out) {
    auto view=[&](int k) { auto z=w+k*d*(n+1); return Curve{z,z+d,a+k*d,d,n}; };
    Env base,top,pred;
    sweep(base,view(0),view(0),0,&top);
    double part[10]={};
    if(mode==3) cap(pred,base,view(0),view(1),p,Row{0,1,n-1,0,1,0},part);
    else sweep(pred,view(1),view(0),mode,nullptr,mode==4?&top:nullptr);
    out[0]=pred.n;
    for(int j=0;j<pred.n;j++){ out[1+2*j]=pred.edge[j]; out[2+2*j]=pred.id[j]; }
}
