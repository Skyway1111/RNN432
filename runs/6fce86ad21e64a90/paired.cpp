// Perturbation experiments call az.tiny's compiled training loop, including for every sham.
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int B=1024, D=8, L=128, prefix=8192, end=16384, never=end+1;
constexpr int edits=4, events=6, modes=6, metrics=20;
using Stock=void (*)(int,int,int,const double*,double*,double*,const int*);
struct State { double w[10], m[10], v[10]; };
struct Tangent { double w[D], m[D], v[D]; };
struct Hessian { double h[D][D], count, small, square; };
static_assert(sizeof(State)==30*sizeof(double) && sizeof(Tangent)==24*sizeof(double));

double rate(int t) {
    return .04/std::sqrt(2.)*(t/16384.)*std::pow(.01, 2.*t/1048576.);
}

void step(Stock train, int t, int n, const double *x, State *s) {
    static const int release[64]={};
    double out[280];
    train(t,1,n,x,s->w,out,release);
}

// On each mask z = A*x+B*y. Accumulate only five scalars to differentiate that piece.
Hessian curvature(const double *w, const double *x, int k, double *gradient=nullptr) {
    const double d[]={w[8]-w[6],w[9]-w[7]};
    double deriv[B], logistic[B], group[B];
    const double C=w[k]*d[k];
    double n=0, small=0, sq=0;
    #pragma omp simd reduction(+:n,small,sq)
    for (int i=0;i<B;++i) {
        double u=x[i], v=x[i+B];
        double f=std::max(0.,w[0]*u), g=std::max(0.,w[1]*u);
        double a=std::max(0.,w[0]*v+w[2]*f+w[3]*g);
        double b=std::max(0.,w[1]*v+w[4]*f+w[5]*g);
        double sign=v<u ? -1. : 1.;
        double z=sign*(a*d[0]+b*d[1]), e=std::exp(-std::abs(z));
        double q=e/(1.+e);
        group[i]=(u>0 ? 4. : 0.)+(a>0 ? 1. : 0.)+(b>0 ? 2. : 0.);
        deriv[i]=sign*(z>0 ? 1.-q : q);
        logistic[i]=q*(1.-q);
        bool on=(k==0 ? a>0 && f>0 : b>0 && g>0);
        double h=on ? logistic[i]*C*C*u*u : 0.;
        sq+=h*h;
        bool near=on && std::abs(z)<1.;
        n+=near;
        small+=near ? h : 0.;
    }
    double sums[8][5]={};
    for (int i=0;i<B;++i) {
        double u=x[i], v=x[i+B], p=logistic[i], g=deriv[i];
        auto b=sums[int(group[i])];
        b[0]+=g*u; b[1]+=g*v;
        b[2]+=p*u*u; b[3]+=p*u*v; b[4]+=p*v*v;
    }
    Hessian result{};
    result.count=n; result.small=small/B; result.square=sq/B;
    auto h=result.h;
    for(int mask : {1,2,3,5,6,7}) {
        double *b=sums[mask], xj[D]={}, yj[D]={};
        if(b[2]==0. && b[0]==0. && b[1]==0.) continue;
        auto add=[&](int i,int j,double v) { h[i][j]+=v; h[j][i]+=v; };
        for(int i=0;i<2;++i) if(mask & (1<<i)) {
            int o=6+i;
            yj[i]=d[i]; yj[o]=w[i];
            add(i,o,b[1]);
            for(int j=0;j<2;++j) if((mask>=4 ? w[j] : -w[j])>0.) {
                int r=2+2*i+j;
                xj[j]+=d[i]*w[r]; xj[r]=d[i]*w[j]; xj[o]+=w[r]*w[j];
                add(j,r,b[0]*d[i]); add(j,o,b[0]*w[r]); add(r,o,b[0]*w[j]);
            }
        }
        for(int i=0;i<D;++i) {
            if(gradient) gradient[i]+=(b[0]*xj[i]+b[1]*yj[i])/B;
            double a=b[2]*xj[i]+b[3]*yj[i], c=b[3]*xj[i]+b[4]*yj[i];
            for(int j=0;j<D;++j) h[i][j]+=a*xj[j]+c*yj[j];
        }
    }
    for(auto &row : result.h) for(double &v : row) v/=B;
    return result;
}

// Compare every training mask directly. Flag sums inside a conservative FP64 error bound.
int different(const double *a,const double *b,const double *x,int &ambiguous) {
    int diff=0, near=0;
    #pragma omp simd reduction(+:diff,near)
    for(int i=0;i<B;++i) {
        double u=x[i], v=x[i+B];
        double f=std::max(0.,a[0]*u), g=std::max(0.,a[1]*u);
        double h=std::max(0.,b[0]*u), l=std::max(0.,b[1]*u);
        for(int j=0;j<2;++j) {
            int r=2+2*j;
            double m=a[j]*v+a[r]*f+a[r+1]*g, n=b[j]*v+b[r]*h+b[r+1]*l;
            diff+=(m>0)!=(n>0);
            near+=std::abs(m)<1e-14*(std::abs(a[j]*v)+std::abs(a[r]*f)+std::abs(a[r+1]*g));
            near+=std::abs(n)<1e-14*(std::abs(b[j]*v)+std::abs(b[r]*h)+std::abs(b[r+1]*l));
        }
    }
    ambiguous+=near;
    return diff;
}

double observe(const double *a,const double *b,int t,int *e) {
    double w=0., y=0.;
    int coord=0;
    for(int i=0;i<10;++i) {
        double d=std::abs(a[i]-b[i]);
        if(d>w) {w=d; coord=i;}
        if(i<2) y=std::max(y,d);
    }
    if(e[0]==never && w>1e-9) {e[0]=t; e[5]=coord;}
    if(e[1]==never && y>1e-9) e[1]=t;
    if(e[2]==never && y>.01) e[2]=t;
    if(e[3]==never && ((a[0]>0)!=(b[0]>0) || (a[1]>0)!=(b[1]>0))) e[3]=t;
    return w;
}

void linear(const State &prior,const State &now,const Hessian &H,Tangent *p,int *ev,
            int t,int nmode,int K,int J,double avg,double shift,double other,double *z) {
    double eta=rate(t), decay=1.-.001*eta, bias=1./std::sqrt(1.-std::pow(.999,t+1));
    double gain[D], grad[D], term[D];
    for(int i=0;i<D;++i) {
        int q=i<6 ? i : i+2;
        grad[i]=10.*(now.m[q]-.9*prior.m[q]);
        double s=std::sqrt(now.v[q])*bias;
        gain[i]=(i<6 ? 1. : 2.)*eta/(s+1e-8);
        term[i]=s==0. ? 0. : now.m[q]*bias*bias/(2.*s*(s+1e-8));
    }
    for(int mode=0;mode<nmode;++mode) for(int j=0;j<2;++j,++p,ev+=2) {
        double g[D]={};
        for(int i=0;i<D;++i) for(int a=0;a<D;++a) g[i]+=H.h[i][a]*p->w[a];
        if(mode==1) g[K]+=(avg-H.h[K][K])*p->w[K];
        if(mode==2) g[K]+=(shift-H.h[K][K])*p->w[K];
        if(mode==3) g[J]+=(other-H.h[J][J])*p->w[J];
        double w=0., a=0.;
        for(int i=0;i<D;++i) {
            p->m[i]=.9*p->m[i]+.1*g[i];
            p->v[i]=.999*p->v[i]+.002*grad[i]*g[i];
            double dm=p->m[i]-(mode==4 ? 0. : term[i]*p->v[i]);
            p->w[i]=decay*p->w[i]-(mode==5 ? .5 : 1.)*gain[i]*dm;
            w=std::max(w,(i<6 ? 1. : .5)*std::abs(p->w[i]));
            if(i<2) a=std::max(a,std::abs(p->w[i]));
        }
        if(ev[0]==never && w>1e-9) ev[0]=t+1;
        if(ev[1]==never && a>1e-9) ev[1]=t+1;
        if(mode==0) z[j]=std::max(z[j],w);
        if(w>1e80) for(int i=0;i<D;++i) {
            p->w[i]*=1e-80; p->m[i]*=1e-80; p->v[i]*=1e-80;
        }
    }
}

// Correct only the *difference* in gradient response, leaving the reference itself unchanged.
void adjust(State &s,const State &old,int k,double delta,double eta,double bias) {
    double m=s.m[k], v=s.v[k], g=10.*(m-.9*old.m[k]);
    double dv=.001*delta*(2.*g+delta);
    double a=std::sqrt(v)*bias, b=std::sqrt(v+dv)*bias;
    double ds=a+b==0. ? 0. : bias*bias*dv/(a+b);
    s.w[k]-=eta*(.1*delta-m*ds/(a+1e-8))/(b+1e-8);
    s.m[k]+=.1*delta;
    s.v[k]+=dv;
}

void control(Stock train, int t,const double *x,const State &ref,const State &base,
             int K,int J,double flat,double shift,State *p,int *ev,double *error) {
    // 4 input edits for each of K,J,+,-,length,mean,shift and a 5-model half-rate family.
    State old[33];
    std::memcpy(old,p,sizeof(old));
    step(train,t,28,x,p);
    step(train,t,5,x,p+28);
    double eta=rate(t), decay=1.-.001*eta, bias=1./std::sqrt(1.-std::pow(.999,t+1));
    for(int i=0;i<28;++i) {
        int m=i/4, k=m==1 ? J : K;
        auto a=old[i].w, b=p[i].w;
        auto e=ev+i*events;
        double desired=base.w[k]+decay*(a[k]-ref.w[k]), delta=desired-b[k];
        if(m<=1) b[k]=desired;
        if(m==2 || m==3) {
            double v=b[J];
            b[J]+=m==2 ? delta : -delta;
            error[0]=std::max(error[0],std::abs(std::abs(b[J]-v)-std::abs(delta)));
        }
        if(m==4 && delta!=0.) {
            double total=0., target=0., u[10];
            for(int j=0;j<10;++j) {
                u[j]=b[j]-decay*a[j];
                total+=u[j]*u[j];
                double r=j==k ? u[j]+delta : u[j];
                target+=r*r;
            }
            if(total>0.) {
                double factor=delta*(2.*u[k]+delta)/(total+std::sqrt(total*target)), actual=0.;
                for(int j=0;j<10;++j) {
                    b[j]+=factor*u[j];
                    double y=b[j]-decay*a[j];
                    actual+=y*y;
                }
                error[1]=std::max(error[1],std::abs(std::sqrt(actual)-std::sqrt(target)));
            } else error[2]+=target>0.;
        }
        if((m==5 || m==6) && e[0]==never)
            adjust(p[i],old[i],K,(m==5 ? flat : shift)*(a[K]-ref.w[K]),eta,bias);
        observe(base.w,b,t+1,e);
    }
    for(int i=28;i<33;++i) for(int j=0;j<10;++j)
        p[i].w[j]=.5*(p[i].w[j]+old[i].w[j]);
    for(int i=29;i<33;++i) observe(p[28].w,p[i].w,t+1,ev+events*(i-1));
}
}

extern "C" void inspect(const double *w,const double *data,int k,double *g,double *h) {
    auto r=curvature(w,data,k,g);
    std::memcpy(h,r.h,sizeof(r.h));
}

extern "C" int advance(Stock train,int start,int n,int k,int controls,const double *data,
                        State *s,State *fork,Tangent *vec,int *ev,int *te,double *stats,double *error) {
    int near=0;
    bool post=start>=prefix;
    int K=2+3*k, J=7-K;
    for(int a=start;a<start+n;a+=L,data+=2*B*L,stats+=metrics) {
        State ref[L+1];
        Hessian H[L];
        double mean=0., other=0., y=1., m=0., ybar=1., mbar=0., last=0.;
        ref[0]=s[0];
        for(int i=0;i<L;++i) {
            auto x=data+2*B*i;
            auto u=s[0].w;
            for(int j=0;j<edits;++j) {
                auto e=ev+j*events;
                if(e[4]==never && different(u,s[j+1].w,x,near)) e[4]=a+i;
            }
            H[i]=curvature(u,x,k);
            mean+=H[i].h[K][K]/L;
            other+=H[i].h[J][J]/L;
            step(train,a+i,5,x,s);
            ref[i+1]=s[0];
            for(int j=0;j<edits;++j) {
                double w=observe(u,s[j+1].w,a+i+1,ev+j*events);
                stats[12+j]=std::max(stats[12+j],w);
            }
        }
        for(int i=0;i<L;++i) {
            int t=a+i;
            auto &p=ref[i], &q=ref[i+1];
            double eta=rate(t), effective=eta/(std::sqrt(q.v[K]/(1.-std::pow(.999,t+1)))+1e-8);
            double h=H[i].h[K][K], shift=H[(i+63)%L].h[K][K], c=.1*effective*h;
            last=effective;
            double C=std::abs(p.w[k]*(p.w[8+k]-p.w[6+k]));
            double sample[]={C,h,h*h,H[i].square,H[i].count,H[i].count==0. ? 1. : 0.,
                             H[i].small,c,c*c,effective,C*C*C,C*C};
            for(int j=0;j<12;++j) stats[j]+=sample[j]/L;
            m=.9*m+.1*h*y; y=(1.-.001*eta)*y-effective*m;
            mbar=.9*mbar+.1*mean*ybar; ybar=(1.-.001*eta)*ybar-effective*mbar;
            linear(p,q,H[i],vec,te,t,post ? modes : 1,K,J,mean,shift,other,stats+16);
            if(controls) control(train,t,data+2*B*i,p,q,K,J,mean-h,shift-h,fork,ev+events*edits,error);
        }
        stats[18]=std::log(std::hypot(y,last*m))/L;
        stats[19]=std::log(std::hypot(ybar,last*mbar))/L;
    }
    return near;
}
