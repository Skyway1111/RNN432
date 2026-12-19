#include <algorithm>
#include <cmath>

namespace {
constexpr double pi=3.141592653589793;
constexpr int n=8;
struct Vec { double x[n]{}; };

Vec combine(double a,const Vec &v,double b,const Vec &w) {
    Vec h;
    for(int i=0;i<n;i++) h.x[i]=a*v.x[i]+b*w.x[i];
    return h;
}
double dot(const Vec &a,const Vec &b) {
    double r=0;
    for(int i=0;i<n;i++) r+=a.x[i]*b.x[i];
    return r;
}

// Per-example gradient at y=x+d b, u=|x|. Write it as sigmoid(-margin)*(u U + b T).
struct Piece {
    Vec U,T;
    double scale,extra;
};

struct Geometry {
    Piece in[2][2],ex[2][2];
    double root[2][2];
    explicit Geometry(const Vec &x,const Vec *J) {
        auto a=x.x;
        double A=a[0]*a[2],B=a[1]*a[3],S=A+B;
        Vec dS{{a[2],a[3],a[0],a[1]}};
        for(int s=0;s<2;s++) for(int r=0;r<2;r++){
            int q=1-2*s,d=1-2*r;
            double slope=r?B:A;
            // Outside overlap the margin is slope*b + (d*q*slope+|a_s d_r| R_rs)*u.
            int k=4+2*r+s;
            double m=d*q*slope+a[s]*a[r+2]*a[k];
            root[s][r]=(S-slope)/m;
            in[s][r]={combine(d,J[s],-1.,Vec{}),combine(-1.,dS,0.,Vec{}),S,0.};
            Vec T;
            T.x[r]=-a[r+2];
            T.x[r+2]=-a[r];
            Vec U=combine(q*d,T,0.,Vec{});
            U.x[s]-=a[r+2]*a[k];
            U.x[r+2]-=a[s]*a[k];
            U.x[k]-=a[s]*a[r+2];
            ex[s][r]={U,T,slope,m};
        }
    }
};

struct Integral {
    Vec F,Q;
    double C[3]{};
    const Vec *dual;
    double variance_scale=1.;
    bool change_v=false,change_m=false;
    void add(double mass,double u,double u2,const Vec &constant,const Vec &linear,
             const Vec &other0,const Vec &other1){
        // Integrated affine moments. u,u2 include mass.
        for(int i=0;i<n;i++) F.x[i]+=constant.x[i]*mass+linear.x[i]*u;
        auto &q0=change_v?other0:constant;
        auto &q1=change_v?other1:linear;
        double ratio=change_v?variance_scale:1.;
        for(int i=0;i<n;i++) Q.x[i]+=ratio*(q0.x[i]*q0.x[i]*mass+q1.x[i]*(2*q0.x[i]*u+q1.x[i]*u2));
        auto &m0=change_m?other0:constant;
        auto &m1=change_m?other1:linear;
        double t0=dot(m0,dual[0]),t1=dot(m1,dual[0]),s0=dot(m0,dual[1]),s1=dot(m1,dual[1]);
        double k=change_m?variance_scale:1.;
        C[0]+=k*(t0*t0*mass+t1*(2*t0*u+t1*u2));
        C[1]+=k*(t0*s0*mass+(t0*s1+t1*s0)*u+t1*s1*u2);
        C[2]+=k*(s0*s0*mass+s1*(2*s0*u+s1*u2));
    }
};

inline double logistic(double v){
    double e=std::exp(-v);
    return e/(1.+e);
}

// r = |x| / |y-x|. A field on an angular interval has a constant gradient direction
// and positive margin proportional to b=|y-x|. Integrate the b coordinate first.
struct Field {
    Vec grad;
    double scale;
    Field(const Piece &p,double r):grad(combine(r,p.U,1.,p.T)),scale(p.scale+r*p.extra) {}
};

struct Rule {
    int size;
    const double *x,*w;
};

void finite(Integral &sum,double a,double b,const Geometry &g,const Vec *J,int s,int d,int kind,
            Rule r,Rule v) {
    if(!(b>a)) return;
    const int sign=(1-2*s)*(1-2*d);
    const bool fixed=kind==1||kind==2;
    const bool mirror=kind==3||kind==5;
    const bool plus=kind==4||kind==6;
    const bool swap=kind==8||kind==10;
    const bool other=mirror||plus||swap||fixed;
    for(int i=0;i<r.size;i++){
        double L=a+(b-a)*r.x[i];
        double R=L+sign; // y/s in b units
        Field h(L<g.root[s][d]?g.ex[s][d]:g.in[s][d],L);
        Field z=h;
        if(fixed) {
            z.grad=combine(-(1-2*d)*L,J[s],0.,Vec{});
            z.scale=g.in[s][d].scale;
        }else if(other){
            bool diagonal=swap||(plus&&R>0.);
            double u=diagonal?std::abs(R):L;
            int t=swap?(R>0?s:1-s):1-s;
            int e=plus&&R>0?d:1-d;
            z=Field(u<g.root[t][e]?g.ex[t][e]:g.in[t][e],u);
        }
        double scale=other?std::min(h.scale,z.scale):h.scale;
        // I1(g), I2(gg), I2(gz) and I2(zz) with 2-D Gaussian Jacobian b.
        double m=0,q=0,c=0,w=0;
        double density=-.5*(L*L+R*R);
        for(int j=0;j<v.size;j++) {
            double t=v.x[j]/scale,t2=t*t;
            double f=logistic(t*h.scale),e=other?logistic(t*z.scale):0;
            double k=t2*v.w[j]*std::exp(density*t2);
            m+=k*f;
            q+=k*t*f*f;
            c+=k*t*f*e;
            w+=k*t*e*e;
        }
        double dx=(b-a)*r.w[i]/(2*pi*scale);
        // q,c,w describe integrated products in basis h,z.
        for(int j=0;j<n;j++){
            double p=h.grad.x[j],l=z.grad.x[j];
            sum.F.x[j]+=dx*m*p;
            sum.Q.x[j]+=dx*(sum.change_v ? sum.variance_scale*(q*p*p+2*c*p*l+w*l*l):q*p*p);
        }
        double a0=dot(h.grad,sum.dual[0]),a1=dot(h.grad,sum.dual[1]);
        double b0=dot(z.grad,sum.dual[0]),b1=dot(z.grad,sum.dual[1]);
        if(!sum.change_m) c=w=0.;
        double k=dx*(sum.change_m ? sum.variance_scale:1.);
        sum.C[0]+=k*(q*a0*a0+2*c*a0*b0+w*b0*b0);
        sum.C[1]+=k*(q*a0*a1+c*(a0*b1+a1*b0)+w*b0*b1);
        sum.C[2]+=k*(q*a1*a1+2*c*a1*b1+w*b1*b1);
    }
}

// Both observations now lie in the overlap and share |margin|=S b.
// Integrate u from a*b to infinity analytically before the 1-D margin integral.
void tail(Integral &sum,double a,const Geometry &g,int s,int d,int kind,Rule v){
    auto &p=g.in[s][d];
    double k=(1-2*s)*(1-2*d);
    Vec T=p.T,U=p.U;
    if(kind==1||kind==2) U=Vec{};
    if(kind>=3&&kind<=6){
        bool diag=kind==4||kind==6;
        auto &q=g.in[1-s][diag?d:1-d];
        U=combine(1.,U,1.,q.U);
        T=combine(2.,T,diag?k:0.,q.U);
    }
    if(kind==8||kind==10) {
        U=Vec{};
        T=combine(2.,T,-k,p.U);
    }
    double m=0,w=0,h=0,qu=0,qb=0;
    for(int j=0;j<v.size;j++){
        double b=v.x[j]/p.scale,mu=-k*b*.5,lim=a*b-mu;
        double f=logistic(v.x[j]);
        double d0=.5*std::sqrt(pi)*std::erfc(lim),e=.5*std::exp(-lim*lim);
        double d1=mu*d0+e,d2=mu*d1+.5*d0+e*a*b;
        double weight=v.w[j]*std::exp(-b*b*.25)*f/(2*pi*p.scale);
        m+=weight*d0*b;
        w+=weight*d1;
        h+=weight*f*d0*b*b;
        qu+=weight*f*d1*b;
        qb+=weight*f*d2;
    }
    sum.add(h,qu,qb,p.T,p.U,T,U);
    for(int i=0;i<n;i++) sum.F.x[i]+=(m-h)*p.T.x[i]+(w-qu)*p.U.x[i];
}

void calculate(const Vec &x,const Vec *J,const Vec *dual,int kind,Rule r,Rule v,double *out){
    Geometry g(x,J);
    Integral sum;
    sum.dual=dual;
    sum.change_v=kind==2||kind==5||kind==6;
    sum.change_m=kind==1||(kind>=3&&kind<=6)||kind==8||kind==10;
    if(kind>=3&&kind<=6) sum.variance_scale=.5;
    if(kind==8||kind==10) sum.variance_scale=kind==8?.25:.5;
    for(int s=0;s<2;s++) for(int d=0;d<2;d++){
        double sign=(1-2*s)*(1-2*d);
        double cuts[6]={0.,g.root[s][d]};
        int k=2;
        if(kind>=3&&kind<=6) cuts[k++]=g.root[1-s][1-d];
        if(kind==4||kind==6||kind==8||kind==10){
            cuts[k++]=-sign;
            if(kind==4||kind==6) cuts[k++]=g.root[1-s][d]-sign;
            else {
                cuts[k++]=g.root[s][1-d]-sign;
                cuts[k++]=-g.root[1-s][1-d]-sign;
            }
        }
        for(int i=1;i<k;i++) for(int j=i;j>0&&cuts[j-1]>cuts[j];j--) std::swap(cuts[j],cuts[j-1]);
        for(int i=1;i<k;i++) if(cuts[i]>0)
            finite(sum,cuts[i-1],cuts[i],g,J,s,d,kind,r,v);
        tail(sum,cuts[k-1],g,s,d,kind,v);
    }
    std::copy(sum.F.x,sum.F.x+n,out);
    std::copy(sum.Q.x,sum.Q.x+n,out+n);
    std::copy(sum.C,sum.C+3,out+2*n);
}
}

extern "C" void moments(int count,int nr,int nv,const double *rule,const Vec *x,const Vec *J,
                        const Vec *dual,const int *kind,double *out) {
    Rule r{nr,rule,rule+nr},v{nv,rule+2*nr,rule+2*nr+nv};
    for(int i=0;i<count;i++)
        calculate(x[i],J+2*i,dual+2*i,kind[i],r,v,out+19*i);
}
