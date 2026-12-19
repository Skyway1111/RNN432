#include <algorithm>
#include <cmath>
#include <cstring>

// All rays are supplied in the original Gaussian coordinates. The multipliers
// are positive, so masks and labels can be shared exactly.
constexpr int B=1024, K=10, D=20;
enum Law { N,L,H,S,Q,A,Bpair };
enum Op { ordinary, rail, momentum, square_only, sham, equal_norm, donor_norm,
          donor_step, common_v, both, donor_step_v, plus, minus, alternate };
struct Spec {int law, op, donor, reference;};
struct Snap {double w[K], m[K], v[K];};
struct Log {double loss, g, step, pressure[2], tang, energy, rms_step, error,
            ce0, g0, norm0, edit, changed, max_gap, dead, p2[2], vedit, skew;};
static_assert(sizeof(Log)==D*sizeof(double));

template<bool pair>
static double kernel(const double *w, const double *x, const double *f, double *g,
                     double lo,double hi,double wt){
    const double d0=w[8]-w[6], d1=w[9]-w[7];
    double a=0,b=0,e=0,h=0,j=0,k=0,o=0,p=0,ce=0;
    #pragma omp simd reduction(+:a,b,e,h,j,k,o,p,ce)
    for (int i=0;i<B;i++){
        double u=x[i], y=x[i+B], m=std::max(0.,w[0]*u), n=std::max(0.,w[1]*u);
        double z=std::max(0.,w[0]*y+w[2]*m+w[3]*n), r=std::max(0.,w[1]*y+w[4]*m+w[5]*n);
        double t=(y<u?-1.:1.)*f[i], margin=t*(d0*z+d1*r),lg=0;
        for(int q=0;q<(pair?2:1);q++){
            double scale=pair?(q?hi:lo):1.;
            double weight=pair?(q?1.-wt:wt):1.;
            double tail=std::exp(-std::abs(margin)*scale);
            lg+=scale*weight*t*(margin>0?1.:tail)/(1.+tail);
            ce+=weight*(std::max(0.,margin)*scale+std::log(1.+tail));
        }
        double gl=z>0?lg*d0:0., gr=r>0?lg*d1:0.;
        a+=gl*y+(m>0?(gl*w[2]+gr*w[4])*u:0.);
        b+=gr*y+(n>0?(gl*w[3]+gr*w[5])*u:0.);
        e+=gl*m; h+=gl*n; j+=gr*m; k+=gr*n;
        o+=lg*z; p+=lg*r;
    }
    double raw[]={a,b,e,h,j,k,-o,-p,o,p};
    for(int i=0;i<K;i++)g[i]=raw[i]/B;
    return ce/B;
}
static double grad(const double *w,const double *x,const double *f,int law,const double *pairs,double *g){
    if(law<A)return kernel<false>(w,x,f+law*B,g,1.,1.,1.);
    const double *r=pairs+3*(law-A);
    return kernel<true>(w,x,f+S*B,g,r[0],r[1],r[2]);
}
static double norm(const double *g){
    double t=0; for(int i=0;i<K;i++)t+=g[i]*g[i]; return std::sqrt(t);
}
static void rescale(double *g, double target, Log &log){
    double r=norm(g);
    if(r==0)log.dead++;
    else for(int i=0;i<K;i++)g[i]*=target/r;
}
static double tangent(const double *g, double t0, double t1, int j){
    return g[2+j]*t0+g[4+j]*t1;
}

// Every full learner sees its own live gradients, even for the donor's law.
// Reference arms precede the corresponding norm or denominator clamps.
extern "C" void advance(int t0, int age, int len, int arms, const Spec *spec,
                        const double *xy, const double *mult, Snap *st, Log *log, double *aux, const double *pairs){
    for(int t=t0;t<t0+len;t++,xy+=2*B,mult+=5*B){
        double lr=.04/std::sqrt(2.)*std::min(t/16384.,1.)*std::max(.01,std::pow(.01,2.*t/1048576.));
        double corr=1./(1.-std::pow(.9,t+1)), scale=1./std::sqrt(1.-std::pow(.999,t+1));
        double frozen=1./std::sqrt(1.-std::pow(.999,age));
        for(int branch=0;branch<arms;branch++){
            auto [law,op,donor,ref]=spec[branch];
            auto &[w,m,v]=st[branch];
            auto &s=log[branch];
            double g[K],gm[K],gv[K],d[K],u[K]={};
            double ce=grad(w,xy,mult,law,pairs,g), r=norm(g);
            std::copy(g,g+K,gm); std::copy(g,g+K,gv);
            double a=w[0], b=-w[1], p=w[6]-w[8], n=w[9]-w[7];
            bool valid=(a>0 && b>0 && p>0 && n>0);
            if(!valid) s.dead++;
            if(donor>=0)grad(w,xy,mult,donor,pairs,d);
            for(int j=0;valid && j<2;j++){
                int k=2+j,l=4+j;
                double z=j?b:a,t1=1./(p*z),t2=1./(n*z),tt=t1*t1+t2*t2;
                double q=tangent(g,t1,t2,j);
                s.pressure[j]-=q;
                s.p2[j]+=q*q;
                s.tang+=q*q/tt;
                if(op==rail){
                    double next=.9*tangent(m,t1,t2,j)+.1*q;
                    m[k]=next*t1/tt; m[l]=next*t2/tt;
                    double den=t1*t1*(frozen*std::sqrt(v[k])+1e-8)+t2*t2*(frozen*std::sqrt(v[l])+1e-8);
                    u[k]=next*t1/den; u[l]=next*t2/den;
                }
                if(donor>=0 || op>=plus){
                    double delta=op>=plus?aux[4*ref+2+j]/std::sqrt(tt):(tangent(d,t1,t2,j)-q)/tt;
                    aux[4*branch+2+j]=delta*std::sqrt(tt);
                    if(op==minus || (op==alternate && (t&1)))delta=-delta;
                    bool rotate=op==sham || op>=plus;
                    if(op==square_only || op==both){ gv[k]+=delta*t1; gv[l]+=delta*t2; }
                    if(op!=square_only){
                        gm[k]+=delta*(rotate?-t2:t1);
                        gm[l]+=delta*(rotate? t1:t2);
                    }
                }
                double center=(n*w[l]-p*w[k])*z/(p*a+n*b);
                double left=-w[k]*z/a,right=w[l]*z/b,target=j?-1.:1.;
                s.error+=std::abs(std::atan(std::min(center,right))-std::atan(target))/(2*M_PI);
                if(left>right)s.changed++;
            }
            if(op==equal_norm) rescale(gm,r,s);
            if(op==donor_norm) {
                rescale(gm,aux[4*ref],s); std::copy(gm,gm+K,gv);
            }
            double de=0,dv=0;
            for(int i=0;i<K;i++){
                de+=(gm[i]-g[i])*(gm[i]-g[i]);
                dv+=(gv[i]-g[i])*(gv[i]-g[i]);
                if(op==rail)continue;
                m[i]=.9*m[i]+.1*gm[i];
                v[i]=.999*v[i]+.001*gv[i]*gv[i];
                if(op==common_v || op==donor_step_v)v[i]=st[ref].v[i];
                u[i]=corr*m[i]/(scale*std::sqrt(v[i])+1e-8);
            }
            if(op==donor_step || op==donor_step_v) rescale(u,aux[4*ref+1],s);
            double size=norm(u), gmnorm=norm(gm);
            double gap=(op==donor_step || op==donor_step_v)?size-aux[4*ref+1]:
                op==donor_norm?gmnorm-aux[4*ref]:op==equal_norm?gmnorm-r:0.;
            s.max_gap=std::max(s.max_gap,std::abs(gap));
            s.loss+=ce; s.g+=r; s.energy+=r*r; s.step+=lr*size; s.rms_step+=lr*lr*size*size;
            s.edit+=std::sqrt(de); s.vedit+=std::sqrt(dv); s.skew+=gmnorm-r;
            if(t==age){ s.ce0=ce; s.g0=r; s.norm0=size; }
            aux[4*branch]=r; aux[4*branch+1]=size;
            for(int i=0;i<K;i++)w[i]=(op==rail?1.:1.-.001*lr)*w[i]-lr*u[i];
        }
    }
}
