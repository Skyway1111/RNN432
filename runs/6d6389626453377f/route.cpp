#include <algorithm>
#include <cmath>
#include <cstring>

// Change one use of the shadow readout in d_j H(C) at the weak input, then resume stock.
constexpr int width=10, batch=1024, groups=7, size=2*groups;
enum Mode {Base, Direct, Other, Norm, Numerator, Confidence, Both};
using Train = void (*)(int,int,int,const double*,double*,double*,const int*);

static inline double logistic(double z) {
    const double e=std::exp(-std::abs(z));
    return (z>0 ? 1. : e)/(1+e);
}

static inline double force(const double *w, const double *xy, int j, double alt, int mode) {
    if (mode==Base || w[0]*w[1]<0) return 0.;
    const double p=w[0]+w[1]>0 ? 1. : -1.;
    const double d=w[8+j]-w[6+j];
    const double b=w[0]*(w[8]-w[6])+w[1]*(w[9]-w[7]);
    const double c=b+w[j]*(alt-d);
    double h=0.,z=0.;
    if (mode==Confidence || mode==Both) {
        #pragma omp simd reduction(+:h,z)
        for (int i=0;i<batch;++i) {
            const double y=p*xy[i+batch];
            const double r=p*xy[i]<0 && y>0 ? y : 0.;
            h+=r*logistic(b*y);
            z+=r*logistic(c*y);
        }
        return ((mode==Both ? alt : d)*z-d*h)/batch;
    }
    #pragma omp simd reduction(+:h)
    for (int i=0;i<batch;++i) {
        const double y=p*xy[i+batch];
        h+=p*xy[i]<0 && y>0 ? y*logistic(b*y) : 0.;
    }
    return (alt-d)*h/batch;
}

extern "C" void route(Train train, int t, int n, int j, const double *data,
                       double *state, double *shadow, double *out, double *stats) {
    int release[2*size]={};
    double before[size][3*width], correction[size];
    for (int step=0; step<n; ++step,++t,data+=2*batch,out+=size*width) {
        std::memcpy(before,state,sizeof(before));
        for (int a=0;a<size;++a)
            correction[a]=force(before[a],data,j,shadow[2*a],a%groups);
        train(t,1,size,data,state,out,release);
        const double lr=.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.);
        const double scale=1./std::sqrt(1.-std::pow(.999,t+1));
        for (int a=0;a<size;++a) {
            double *w=state+a*30,*m=w+10,*v=m+10,*prior=before[a];
            double *alt=shadow+2*a,*log=stats+6*a;
            const int mode=a%groups, i=mode==Other ? 1-j : j;
            const double u=correction[a];
            const double g=10*(m[8+j]-.9*prior[18+j]);
            alt[1]=.999*alt[1]+.001*g*g;
            alt[0]=(1.-.001*lr)*alt[0]-2*lr*m[8+j]/(scale*std::sqrt(alt[1])+1e-8);
            log[0]+=u;
            log[1]+=std::abs(u);
            if (u!=0.) {
                const double modified=10*(m[i]-.9*prior[10+i])+u;
                const double mm=m[i]+.1*u;
                const double vv=mode==Numerator ? v[i] : .999*prior[20+i]+.001*modified*modified;
                const double to=(1.-.001*lr)*prior[i]-lr*mm/(scale*std::sqrt(vv)+1e-8);
                log[2]+=std::abs(to-w[i]);
                if (mode==Norm) {
                    double x=0.,y=0.;
                    for (int c=0;c<10;++c) {
                        const double s=w[c]-prior[c], r=c==i ? to-prior[c] : s;
                        x+=s*s;
                        y+=r*r;
                    }
                    const double f=std::sqrt(y/x);
                    double test=0.;
                    for (int c=0;c<10;++c) {
                        w[c]=prior[c]+f*(w[c]-prior[c]);
                        const double d=w[c]-prior[c];
                        test+=d*d;
                    }
                    log[3]=std::max(log[3],std::abs(std::sqrt(test)-std::sqrt(y)));
                } else {
                    m[i]=mm;
                    v[i]=vv;
                    w[i]=to;
                }
            }
            log[4]=std::max(log[4],std::abs(alt[0]));
            log[5]=std::max(log[5],std::abs(u));
        }
        for (int a=0;a<size;++a) std::memcpy(out+a*width,state+a*30,width*sizeof(double));
    }
}
