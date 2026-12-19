#include <algorithm>
#include <cmath>
#include <cstring>

// Keep the native reduction and update. Intervene only at one use of the readout.
using Train = void (*)(int,int,int,const double*,double*,double*,const int*);
constexpr int WIDTH=10, BATCH=1024, NARM=96, STATE=30, FIELDS=10, AUX=16;
enum Route { None, Quiet, Active, All, Qzero, Azero, Qfixed, Afixed, Qflip,
             AllLogit, OnlyLogit, Qlogit, Xzero, Literal };
enum Control { Both, Other, Num, Den, Length };
enum Swap { Keep, Shadow, Variance, Joint, Null, Reverse, Origin };
enum Record { Alt, AltV, Original, Dose, Signed, Change, LengthError, Event,
              AtA, AtD, AtS, First, Power, G0, G1, L1 };

inline double logistic(double value) {
    const double e=std::exp(-std::abs(value));
    return (value>0 ? 1. : e)/(1+e);
}

static inline double quiet(const double *w, const double *xy, int j, double alt, int mode) {
    if (w[0]*w[1]<0) return 0.;
    const double p=w[0]+w[1]>0 ? 1. : -1.;
    const double d=w[8+j]-w[6+j];
    const double b=w[0]*(w[8]-w[6])+w[1]*(w[9]-w[7]);
    const double c=b+w[j]*(alt-d);
    double h=0.,z=0.;
    if (mode==OnlyLogit || mode==Qlogit) {
        #pragma omp simd reduction(+:h,z)
        for (int i=0;i<BATCH;++i) {
            const double y=p*xy[i+BATCH];
            const double r=p*xy[i]<0 && y>0 ? y : 0.;
            h+=r*logistic(b*y);
            z+=r*logistic(c*y);
        }
        return ((mode==Qlogit ? alt : d)*z-d*h)/BATCH;
    }
    #pragma omp simd reduction(+:h)
    for (int i=0;i<BATCH;++i) {
        const double y=p*xy[i+BATCH];
        h+=p*xy[i]<0 && y>0 ? y*logistic(b*y) : 0.;
    }
    return (alt-d)*h/BATCH;
}

// Re-evaluate the weak input derivative using a changed probability or contrast.
static double explicit_site(const double *w,const double *xy,int j,double prob,double coeff) {
    const int k=1-j;
    const double aj=w[j], ak=w[k], d=w[8+k]-w[6+k];
    const double r=w[2+3*j], u=w[2+2*j+k], c=w[2+2*k+j], K=w[2+3*k];
    double g=0.;
    #pragma omp simd reduction(+:g)
    for (int i=0;i<BATCH;++i) {
        const double x=xy[i], y=xy[i+BATCH];
        const double hj=std::max(0.,aj*x), hk=std::max(0.,ak*x);
        const double z=std::max(0.,aj*y+r*hj+u*hk), t=std::max(0.,ak*y+c*hj+K*hk);
        const double label=y<x ? -1. : 1.;
        const double delta=label*logistic(label*(prob*z+d*t));
        const double f=hj>0 ? x : 0.;
        g+=delta*((z>0 ? coeff*(y+r*f) : 0.)+(t>0 ? d*c*f : 0.));
    }
    return g/BATCH;
}

static double correction(const double *w,const double *m,const double *xy,int j,int mode,
                         double *log) {
    const int k=1-j;
    const double d=w[8+j]-w[6+j],alt=log[Alt],g=10*(m[j]-.9*w[10+j]);
    if (mode==Quiet || mode==Qzero || mode==Qfixed || mode==Qflip || mode==Qlogit) {
        const double val=mode==Qzero ? 0. : mode==Qfixed ? log[Original] : mode==Qflip ? -d : alt;
        return quiet(w,xy,j,val,mode);
    }
    if (mode==AllLogit || mode==OnlyLogit)
        return explicit_site(w,xy,j,alt,mode==AllLogit ? alt : d)-g;
    // g_aj = d_j h_j + R_kj g_Rkj/a_j, including feedback through R_jj.
    const int c=2+2*k+j;
    const double val=mode==Azero || mode==Xzero ? 0. : mode==Afixed ? log[Original] : alt;
    const double delta=std::abs(d)>1e-8 && std::abs(w[j])>1e-8
        ? (val-d)*((g-w[c]*(10*(m[c]-.9*w[10+c]))/w[j])/d)
        : explicit_site(w,xy,j,d,val)-g;
    if (mode==Active || mode==Xzero) return delta-quiet(w,xy,j,val,mode);
    return delta;
}

extern "C" void transfer(Train train,int t,int n,int arms,int j,int p,const int *configs,
                         const double *data,double *state,double *aux,double *out) {
    const int release[2*NARM]={};
    double copy[NARM][STATE];
    for (int h=0;h<n;++h,++t,data+=2*BATCH,out+=WIDTH*arms) {
        std::memcpy(copy,state,arms*STATE*sizeof(double));
        train(t,1,arms,data,state,out,release);
        const double lr=.04/std::sqrt(2.)*std::min(1.,t/16384.)*std::pow(.01,2.*t/1048576.);
        const double scale=1./std::sqrt(1.-std::pow(.999,t+1));
        for (int a=0;a<arms;++a) {
            const int *cfg=configs+a*FIELDS;
            const int mode=cfg[1],lo=cfg[2],hi=cfg[3],ctrl=cfg[4],swap=cfg[5],when=cfg[6];
            double *w=state+a*STATE,*m=w+WIDTH,*v=m+WIDTH,*log=aux+a*AUX;
            const double *prev=copy[a];
            const double g=10*(m[8+j]-.9*prev[18+j]);
            double u=0.;
            const bool enabled=mode && lo<=t && t<hi;
            double exact=0.;
            const bool drop=enabled && (mode==Azero || mode==Literal);
            if (drop) {
                const int k=1-j,K=2+3*k,c=2+2*k+j;
                exact=mode!=Literal && prev[j]*prev[k]>0
                    ? prev[c]*(10*(m[K]-.9*prev[10+K]))/prev[k]
                    : explicit_site(prev,data,j,prev[8+j]-prev[6+j],0.);
                u=exact-10*(m[j]-.9*prev[10+j]);
            } else if (enabled) u=correction(prev,m,data,j,mode,log);
            log[AltV]=.999*log[AltV]+.001*g*g;
            log[Alt]=(1.-.001*lr)*log[Alt]-2*lr*m[8+j]/(scale*std::sqrt(log[AltV])+1e-8);
            log[Dose]+=std::abs(u);
            log[Signed]+=u; log[Power]+=u*u;
            const int i=ctrl==Other ? 1-j : j;
            const double grad=10*(m[i]-.9*prev[10+i]);
            log[G0]=grad; log[G1]=grad+u;
            if (u!=0. || drop) {
                const bool precise=drop && i==j;
                const double target=precise ? exact : grad+u;
                const double mm=ctrl==Den ? m[i] : precise ? .9*prev[10+i]+.1*exact : m[i]+.1*u;
                const double vv=ctrl==Num ? v[i] : .999*prev[20+i]+.001*target*target;
                const double to=(1.-.001*lr)*prev[i]-lr*mm/(scale*std::sqrt(vv)+1e-8);
                log[Change]+=std::abs(to-w[i]);
                if (ctrl==Length) {
                    double x=0.,y=0.;
                    for (int c=0;c<WIDTH;++c) {
                        const double s=w[c]-prev[c],r=c==i ? to-prev[c] : s;
                        x+=s*s;y+=r*r;
                    }
                    const double f=std::sqrt(y/x);
                    double test=0.;
                    for (int c=0;c<WIDTH;++c) {
                        w[c]=prev[c]+f*(w[c]-prev[c]);
                        const double diff=w[c]-prev[c];
                        test+=diff*diff;
                    }
                    log[LengthError]=std::max(log[LengthError],std::abs(std::sqrt(test)-std::sqrt(y)));
                } else {m[i]=mm;v[i]=vv;w[i]=to;}
            }
            if (cfg[7]>0 && t>=cfg[8] && t<cfg[9]) {
                const int site=cfg[7],c=2+2*(1-j)+j;
                const double gc=10*(m[c]-.9*prev[10+c]);
                const int index=site==2 ? 2+3*j : c;
                const double change=site==3 ? 3*gc : site==4 ? -.75*gc : -gc;
                const double now=site==1 ? 0. : 10*(m[index]-.9*prev[10+index])+change;
                const double mm=.9*prev[10+index]+.1*now;
                const double vv=.999*prev[20+index]+.001*now*now;
                m[index]=mm;
                v[index]=vv;
                w[index]=(1.-.001*lr)*prev[index]-lr*mm/(scale*std::sqrt(vv)+1e-8);
            }
            if (swap && !log[Event] && (when==t+1 || (when<0 && t+1>=-when && p*w[j]<0))) {
                log[Event]=t+1;
                log[AtA]=p*w[j];log[AtD]=p*(w[8+j]-w[6+j]);log[AtS]=p*log[Alt];
                const double target=swap==Reverse ? -log[Alt] : swap==Origin ? log[Original] : log[Alt];
                const double diff=.5*(target-(w[8+j]-w[6+j]));
                if (swap!=Variance) {
                    w[8+j]+=diff;
                    w[6+j]+=swap==Null ? diff : -diff;
                }
                if (swap==Variance || swap==Joint) v[6+j]=v[8+j]=log[AltV];
            }
            for (int q=0;q<WIDTH;++q) log[L1]+=std::abs(w[q]-prev[q]);
            std::memcpy(out+a*WIDTH,w,WIDTH*sizeof(double));
            if (cfg[7]==-1 && p*w[j]<0) {
                log[First]=t+1;
                return;
            }
        }
    }
}
