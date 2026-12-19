#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int b=1024, n=10;
constexpr double pi=3.141592653589793;
using std::abs;
using std::sqrt;
using std::max;

struct State {
    double w[n], m[n], v[n];
};
struct Arm {
    double kind, beta, beta2;
};
struct Shape {
    double S=0, c[2]{}, lo[2]{}, hi[2]{}, d[2]{};
    int j[2]{};
    bool ok=false;
    explicit Shape(const double *w) {
        if(w[0]*w[1]>=0) return;
        j[0]=w[0]<0; j[1]=1-j[0];
        for(int i=0;i<2;i++){
            d[i]=w[8+i]-w[6+i];
            S-=w[i]*d[i];
            if(w[i]*d[i]>=0) return;
        }
        for(int a=0;a<2;a++){
            int p=j[0], q=j[1], k=j[a];
            double u=abs(w[k]);
            lo[a]=-u*w[2+2*p+k]/w[p];
            hi[a]=-u*w[2+2*q+k]/w[q];
            c[a]=u*(w[2+k]*d[0]+w[4+k]*d[1])/S;
        }
        ok=true;
    }
};

inline double residual(double z,double t) {
    double a=std::exp(-abs(z));
    return t*(z*t>0 ? 1.:a)/(1.+a);
}

// True network gradient, accumulated first at the two final gates.
template<int count>
void grad(const double *w,const double *x,const double *y,double *g) {
    double p=w[0], q=w[1], d=w[8]-w[6], e=w[9]-w[7];
    double f=0,h=0,i=0,j=0,k=0,l=0,m=0,o=0;
    #pragma omp simd reduction(+:f,h,i,j,k,l,m,o)
    for(int a=0;a<count;a++){
        double p0=max(0.,x[a]*p),q0=max(0.,x[a]*q);
        double p1=max(0.,p*y[a]+(p0*w[2]+q0*w[3]));
        double q1=max(0.,q*y[a]+(p0*w[4]+q0*w[5]));
        double err=residual(d*p1+e*q1,x[a]>y[a]?-1.:1.);
        double dp=p1>0?d*err:0.,dq=q1>0?e*err:0.;
        f+=y[a]*dp+(p0>0?x[a]*(w[2]*dp+w[4]*dq):0.);
        h+=y[a]*dq+(q0>0?x[a]*(w[3]*dp+w[5]*dq):0.);
        i+=p0*dp; j+=q0*dp; k+=p0*dq; l+=q0*dq;
        m+=p1*err; o+=q1*err;
    }
    double raw[]={f,h,i,j,k,l,-m,-o,m,o};
    for(int a=0;a<n;a++) g[a]=raw[a]/count;
}

// Half-line Gaussian integration by parts. quadrature has logistic z^2/2 and weights.
double mu(double S,double c,double sign,const double *quad) {
    double t=1./(S*S*(1+c*c)),factor=0.;
    #pragma omp simd reduction(+:factor)
    for(int i=0;i<48;i++) factor+=quad[48+i]*std::exp(-t*quad[i]);
    return (c*factor/sqrt(1+c*c)-sign/sqrt(2.))/(2*sqrt(2*pi));
}
void pullback(const double *w,const Shape &z,int a,double delta,double *out) {
    double c=z.c[a];
    int j=z.j[a];
    out[j]+=delta*c*z.S/w[j];
    for(int i=0;i<2;i++){
        out[i]+=delta*c*z.d[i];
        out[2+2*i+j]+=delta*abs(w[j])*z.d[i];
        double v=delta*(w[2+2*i+j]*abs(w[j])+c*w[i]);
        out[8+i]+=v; out[6+i]-=v;
    }
}
bool innovation(const double *w,const double *x,const double *y,const double *quad,double *out) {
    Shape z(w);
    if(!z.ok||z.S<1.) return false;
    double pos=0,neg=0;
    #pragma omp simd reduction(+:pos,neg)
    for(int a=0;a<b;a++){
        double u=abs(x[a]),c=x[a]>0?z.c[0]:z.c[1];
        double r=residual(z.S*(c*u-y[a]),x[a]>y[a]?-1.:1.)*u;
        pos+=x[a]>0?r:0.;
        neg+=x[a]>0?0.:r;
    }
    for(int a=0;a<2;a++){
        double delta=(a==0?pos:neg)/b-mu(z.S,z.c[a],1-2*a,quad);
        pullback(w,z,a,delta,out);
    }
    return true;
}

bool response(const double *w,const double *x,const double *y,const double *quad,int kind,double *gm){
    Shape z(w);
    if(!z.ok||z.S<1.) return false;
    double op[]={-1.,1.,-2.,-.5,-1.};
    double pos=0,neg=0;
    for(int swap=0;swap<2;swap++){
        #pragma omp simd reduction(+:pos,neg)
        for(int i=0;i<b;i++){
            double u=abs(x[i]),v=z.S*(x[i]-y[i]),c=x[i]>0?z.c[0]:z.c[1];
            double off=z.S*(u*c-x[i]),e=std::exp(-abs(v));
            double t=v>0?-1.:1.;
            double r=kind==15 ? off*e/((1+e)*(1+e)):residual(v+off,t)-residual(v,t);
            pos+=x[i]>0?u*r:0.;
            neg+=x[i]>0?0.:u*r;
        }
        std::swap(x,y);
    }
    double derivative=0.;
    if(kind==15) {
        #pragma omp simd reduction(+:derivative)
        for(int j=0;j<48;j++){
            double t=quad[j]/(2*z.S*z.S);
            derivative+=quad[48+j]*std::exp(-t)*(1.+2*t);
        }
        derivative/=8*sqrt(pi);
    }
    for(int a=0;a<2;a++){
        double s=1-2*a,c=z.c[a];
        double expected=kind==15?(c-s)*derivative:mu(z.S,c,s,quad)-mu(z.S,s,s,quad);
        pullback(w,z,a,op[kind-11]*((a==0?pos:neg)/(2*b)-expected),gm);
    }
    return true;
}

struct Data {
    alignas(64) double pair[3][2*b]{};
    const double *x{}, *y{}, *aux{};
    void assign(const double *a,const double *a2) {
        x=a; y=a+b; aux=a2;
        if(!aux) return;
        for(int i=0;i<b/2;i++){
            int j=i+b/2;
            double u=abs(x[i]),v=y[i];
            for(auto &p:pair) {p[i]=u; p[b+i]=v;}
            pair[0][j]=-u; pair[0][b+j]=-v;
            pair[1][j]=v>0?-v:-u; pair[1][b+j]=v>0?-u:-v;
            pair[2][j]=-abs(x[j]); pair[2][b+j]=y[j];
        }
    }
};

bool gradients(const double *w,int kind,const Data &data,const double *quad,const double *bias,double *gm,double *gv){
    auto x=data.x,y=data.y;
    if(kind>=3&&kind<=7){
        auto a=data.pair[kind==7 ? 2:(kind-3)%2];
        grad<b>(w,a,a+b,gm);
        if(kind==5||kind==6) std::copy(gm,gm+n,gv);
        else grad<b>(w,x,y,gv);
        return true;
    }
    grad<b>(w,x,y,gv);
    std::copy(gv,gv+n,gm);
    if(kind==0) return true;
    if(kind<=2||kind>=16){
        double delta[n]{};
        if(!innovation(w,x,y,quad,delta)) return false;
        double *target=kind==2?gv:gm;
        for(int k=0;k<n;k++) target[k]-=delta[k];
        if(kind>=16) {
            Shape z(w);
            for(int a=0;a<2;a++) pullback(w,z,a,bias[2*(kind-16)+a],gm);
        }
        return true;
    }
    double tmp[n];
    if(kind==8||kind>=11) grad<b>(w,y,x,tmp);
    if(kind==9) grad<b>(w,data.aux,data.aux+b,tmp);
    if(kind==10){
        grad<b/2>(w,x,y,gm);
        grad<b/2>(w,y,x,tmp);
    }
    for(int k=0;k<n;k++) gm[k]=(gm[k]+tmp[k])*.5;
    return kind<11||response(w,x,y,quad,kind,gm);
}

// Generic angular oracle for events outside the overlap orientation.
void sectors(const double *w,double &err,double &tie) {
    for(int s:{1,-1}){
        double h[]={max(0.,w[0]*s),max(0.,w[1]*s)};
        double c[]={h[0]*w[2]+h[1]*w[3],h[0]*w[4]+h[1]*w[5]};
        double cuts[]={-pi/2,std::atan(-c[0]/w[0]),std::atan(-c[1]/w[1]),s*pi/4,pi/2};
        for(int i=1;i<4;i++) for(int j=i;j>0&&cuts[j]<cuts[j-1];--j) std::swap(cuts[j],cuts[j-1]);
        for(int j=0;j<4;j++){
            double a=cuts[j],b0=cuts[j+1],t=std::tan(.5*(a+b0)),A=0,C=0;
            for(int i=0;i<2;i++) if(w[i]*t+c[i]>0){
                A+=(w[8+i]-w[6+i])*w[i]; C+=(w[8+i]-w[6+i])*c[i];
            }
            if(A==0&&C==0) tie+=b0-a;
            double z=A==0?a:std::clamp(std::atan(-C/A),a,b0);
            for(double r:{a,b0}) {
                double x=std::tan(.5*(r+z));
                if((A*x+C>0)!=(x<s)) err+=abs(r-z);
            }
        }
    }
    err/=2*pi; tie/=2*pi;
}

void deviations(const Shape &z,double *e) {
    for(int i=0;i<2;i++) e[i]=z.ok?z.c[i]-(1-2*i):0.;
}

// Group sums over contiguous intervals (last interval is +2049 through +4096).
void measure(const double *w,const double *previous,const double *old,const double *gm,
             const double *gv,double stepnorm,bool used,double *out) {
    Shape z(w);
    double err=0,tie=0,miss=0,e[2];
    deviations(z,e);
    if(z.ok){
        for(int a=0;a<2;a++){
            int s=1-2*a;
            double h=z.hi[a],l=z.lo[a];
            double cut=h<l?h:z.c[a];
            err+=abs(std::atan(cut)-s*pi/4)/(2*pi);
            if(h<l) tie+=(std::atan(l)-std::atan(h))/(2*pi);
            if(!(l<s&&s<h)) miss++;
        }
    }else sectors(w,err,tie);
    double ng=0,nv=0;
    for(int k=0;k<n;k++){ng+=gm[k]*gm[k];nv+=gv[k]*gv[k];}
    const double vals[]={err,tie,e[0],e[1],e[0]*e[0],e[1]*e[1],e[0]*e[1],
                         e[0]*previous[0],e[1]*previous[1],e[0]*old[0],e[1]*old[1],
                         ng,nv,stepnorm,!z.ok?1.:0.,miss,!used?1.:0.,1.};
    for(int k=0;k<18;k++)out[k]+=vals[k];
    for(double a:e) {
        double b=abs(a);
        out[18]+=b>.001;
        out[19]+=b>.001?b:0.;
        out[20]+=b;
        out[21]+=b*b*b*b;
        out[22]+=b*z.S>.25;
        out[23]+=b*z.S>.25?b:0.;
    }
}
}

extern "C" void run(int start,int steps,int arms,const double *x,const double *aux,const double *quad,
                    const Arm *cfg,const double *schedule,State *state,double *hist,double *sums, double *last) {
    Data data;
    for(int t=0;t<steps;t++) {
        int it=start+t;
        double rate=.04/sqrt(2.)*std::min(it/16384.,1.)*max(.01,std::pow(.01,it/524288.));
        data.assign(x+t*2*b,it>=8192?aux+t*2*b:nullptr);
        for(int a=0;a<arms;a++){
            State &st=state[a];
            const auto &p=cfg[a];
            double *lag=hist+a*6;
            if(it==8192) {deviations(Shape(st.w),lag); std::copy(lag,lag+2,lag+2);}
            lag[4]*=p.beta; lag[5]*=p.beta2;
            double scale=rate/(1.-lag[4]),bias=1./sqrt(1.-lag[5]),norm=0.;
            double gm[n],gv[n];
            int age=std::max(0,it-8192),block=age<64?age/16:3+age/64;
            bool used=gradients(st.w,p.kind,data,quad,schedule+8*block,gm,gv);
            for(int i=0;i<n;i++){
                st.m[i]=p.beta*st.m[i]+(1.-p.beta)*gm[i];
                st.v[i]=p.beta2*st.v[i]+(1.-p.beta2)*gv[i]*gv[i];
                double step=-scale*st.m[i]/(bias*sqrt(st.v[i])+1.e-8);
                st.w[i]=st.w[i]*(1.-rate*.001)+step;
                norm+=step*step;
                if(t+1==steps) {
                    last[(a*2)*n+i]=gm[i]; last[(a*2+1)*n+i]=gv[i];
                }
            }
            if(it>=8192) {
                measure(st.w,lag,lag+2,gm,gv,norm,used,sums+a*24);
                std::copy(lag,lag+2,lag+2);
                deviations(Shape(st.w),lag);
            }
        }
    }
}
