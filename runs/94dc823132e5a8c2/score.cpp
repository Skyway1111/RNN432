// Integrate the final Gaussian on the three label bands of each prefix.
#include <algorithm>
#include <cassert>
#include <cmath>
using std::min;
using std::max;
constexpr int D=16, N=10, L=9, K=10;
constexpr double bound=10.;
double cdf(double x) { return .5*std::erfc(-.7071067811865475244*x); }

struct Problem {
    int a,b;
    double s,m,offset;
    int q(int j) const { return (j==a)-(j==b); }
    template<class F> void bands(double l,double h,F add) const {
        const int y[]={b,9,a};
        const double cut[]={s,m,bound};
        int k=l>=m ? 2 : l>=s;
        while(l<h) {
            double r=min(h,cut[k]);
            if(l<r) {
                double p=l>0 ? cdf(-l)-cdf(-r) : cdf(r)-cdf(l);
                add(k,y[k],p,.5*p*(k-1+offset));
            }
            ++k;
            l=r;
        }
    }
};

struct Envelope {
    int n=0, winner[(D+1)*N];
    double right[(D+1)*N];
    void add(double r,int j) {
        if(r<=(n ? right[n-1] : -bound)) return;
        if(!n || j!=winner[n-1]) {
            assert(n<(D+1)*N);
            winner[n++]=j;
        }
        right[n-1]=r;
    }
    void total(const Problem &p,double *z,bool binary) const {
        double l=-bound;
        for(int i=0;i<n;++i) {
            const int j=winner[i], q=p.q(j);
            if(binary || q || j==9)
                p.bands(l,right[i],[&](int k,int y,double m,double f) {
                    if(binary) z[2]+=q*f;
                    else {
                        z[0]+=q*f; z[3+k]+=q*f;
                        if(j==y) {z[1]+=m; z[6+k]+=m;}
                    }
                });
            l=right[i];
        }
        assert(l==bound);
    }
};

static void changes(const Problem& p,const Envelope &plus,const Envelope& minus,double *z) {
    int i=0,j=0;
    double l=-bound;
    while(l<bound) {
        int a=plus.winner[i], b=minus.winner[j];
        double r=min(plus.right[i],minus.right[j]);
        if(a!=b) {
            int k=(p.q(a) && p.q(b)) ? 0 : (a==9 || b==9) ? 1 : 2;
            p.bands(l,r,[&](int,int y,double m,double f) {
                z[0]+=m; z[1+k]+=m;
                z[4+(a==y ? 0 : b==y ? 1 : 2)]+=m;
                z[7+k]+=f*(p.q(a)-p.q(b));
            });
        }
        i+=r==plus.right[i]; j+=r==minus.right[j];
        l=r;
    }
}

static void sweep(const double *w,const double *b,const Problem &p,Envelope &all,Envelope &two) {
    double knots[D+1];
    int n=0;
    for(int i=0;i<D;++i) if(w[i]!=0) {
        double x=-b[i]/w[i];
        if(x>-bound && x<bound) {
            int j=n++;
            while(j && knots[j-1]>x) {knots[j]=knots[j-1];--j;}
            knots[j]=x;
        }
    }
    knots[n++]=bound;
    double l=-bound;
    for(int k=0;k<n;++k) {
        double h=knots[k],x=.5*(l+h);
        if(h<=l) continue;
        double u[N]={},v[N]={};
        int active=0;
        const double *col=nullptr;
        for(int i=0;i<D;++i) if(b[i]+w[i]*x>0) {
            col=w+D+i*N;
            ++active;
            for(int j=0;j<N;++j) {
                u[j]+=b[i]*col[j]; v[j]+=w[i]*col[j];
            }
        }
        if(active<2) {
            // A single nonzero activation ranks by its readout column, even at a knot.
            int a=min(p.a,p.b),c=max(p.a,p.b);
            all.add(h,active ? int(std::max_element(col,col+N)-col) : 0);
            two.add(h,active && col[c]>col[a] ? c : a);
            l=h;
            continue;
        }
        double intercept=u[p.a]-u[p.b],slope=v[p.a]-v[p.b];
        if(slope==0)
            two.add(h,intercept==0 ? min(p.a,p.b) : intercept>0 ? p.a : p.b);
        else {
            double cut=std::clamp(-intercept/slope,l,h);
            two.add(cut,slope>0 ? p.b : p.a);
            two.add(h,slope>0 ? p.a : p.b);
        }
        int best=0;
        for(int i=1;i<N;++i) {
            double a=u[i]+l*v[i],b0=u[best]+l*v[best];
            if(a>b0 || (a==b0 && v[i]>v[best])) best=i;
        }
        // Each winner can be displaced only by a steeper line.
        while(l<h) {
            double r=h;
            int next=-1;
            for(int i=0;i<N;++i) if(v[i]>v[best]) {
                double t=(u[best]-u[i])/(v[i]-v[best]);
                if(t<r) { r=t; next=i; }
            }
            if(r>l) {all.add(r,best); l=r;}
            if(next<0) break;
            best=next;
        }
    }
}

// Input arms ordered plus, minus. The final arm can be an untreated reference.
extern "C" void score(int rows,int arms,const double *labels,const double *w,const double *b,
                      double *out,double *pairs) {
    for(int i=0;i<rows;++i) {
        const double *r=labels+5*i;
        Problem p{int(r[0]),int(r[1]),r[2],r[3],r[4]};
        Envelope arms2[2];
        for(int j=0;j<arms;++j) {
            Envelope &a=arms2[j%2],binary;
            a.n=0;
            sweep(w+j*(D+N*D),b+D*(rows*j+i),p,a,binary);
            double *z=out+(j*rows+i)*L;
            a.total(p,z,false);
            binary.total(p,z,true);
            if(j%2) changes(p,arms2[0],a,pairs+K*((j/2)*rows+i));
        }
    }
}
