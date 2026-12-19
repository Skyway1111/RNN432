#include <algorithm>
#include <cmath>
#include <cstring>

// The ordinary step always comes from az/tiny.cpp. Only within-branch edits are made here.
constexpr int cut=1536, batch=1024, P=10, maxarms=64;
using Train = void (*)(int,int,int,const double*,double*,double*,const int*);
enum Rule {Stock, Direction, Length, Global, Clock, Epsilon, Silent, Active, Pulse64, Pulse512};

static inline void split(const double *w, const double *xy, double *q) {
    const double a=w[0], b=w[1];
    double sum=0;
    if (a*b>=0) {
        const double p=a+b>=0 ? 1. : -1.;
        const double slope=a*(w[8]-w[6])+b*(w[9]-w[7]);
        #pragma omp simd reduction(+:sum)
        for (int i=0;i<batch;++i) {
            const double y=p*xy[i+batch], z=y*slope;
            const double e=std::exp(-std::abs(z));
            sum += p*xy[i]<0 && y>0 ? y*(z>0 ? 1. : e)/(1.+e) : 0.;
        }
    }
    q[0]=.9*q[0]+(.1/batch)*sum*a;
    q[1]=.9*q[1]+(.1/batch)*sum*b;
}

extern "C" void history(int n, const double *path, const double *xy, double *q) {
    for (int i=0; i<n; ++i) split(path+i*P,xy+2*i*batch,q);
}

extern "C" int advance(Train train, int start, int n, int arms, const int *rule,
        const double *gap, const double *data, double *state, double *q,
        double *out, double *stats) {
    if (arms>maxarms) return 1;
    int release[2*maxarms]={};
    double old[maxarms][P];
    for (int t=start;t<start+n;++t,data+=2*batch,out+=arms*P) {
        const int h=t+1-cut;
        const double lr=.04/std::sqrt(2.)*std::min(t/16384.,1.)*std::max(.01,std::pow(.01,2.*t/1048576.));
        const double displaced=std::pow(.999,h);
        const double scale=1./std::sqrt(1.-std::pow(.999,t+1));
        const double fresh=1./std::sqrt(1.-displaced), rate=lr/(1.-std::pow(.9,h));
        for (int a=0;a<arms;++a) {
            std::memcpy(old[a],state+3*P*a,P*sizeof(double));
            if (rule[a]==Silent || rule[a]==Active) split(old[a],data,q+2*a);
        }
        train(t,1,arms,data,state,out,release);
        for (int a=0;a<arms;++a) {
            const int mode=rule[a];
            const double *origin=old[a], *add=gap+P*a;
            double *w=state+3*P*a,*m=w+P,*v=m+P,*log=stats+6*a;
            double target=-1.,delta[P];
            if (mode==Clock || mode==Epsilon) {
                for (int i=0;i<P;++i) {
                    if (mode==Clock)
                        w[i]=(1.-.001*lr)*origin[i]-rate*m[i]/(fresh*std::sqrt(v[i])+1e-8);
                    else if (add[i]>0)
                        w[i]=(1.-.001*lr)*origin[i]-lr*m[i]/(scale*std::sqrt(v[i])+1e-12);
                }
            }
            if ((mode==Pulse64 && h==64) || (mode==Pulse512 && h==512))
                for (int i=0;i<P;++i) v[i]+=displaced*add[i];

            if (mode==Silent || mode==Active) {
                for (int i=6;i<P;++i) if (add[i]>0) {
                    const double lo=1./(scale*std::sqrt(v[i])+1e-8);
                    const double hi=1./(scale*std::sqrt(v[i]+displaced*add[i])+1e-8);
                    const double mq=(i<8 ? -1. : 1.)*q[2*a+i%2];
                    const double slow=mode==Silent ? m[i]-mq : mq;
                    w[i]+=lr*slow*(lo-hi);
                }
            }
            if (mode==Direction || mode==Length || mode==Global) {
                double want=0.,have=0.;
                for (int i=0;i<P;++i) {
                    const double low=w[i]-origin[i];
                    double high=low;
                    if (add[i]>0 && mode!=Global) {
                        const double denominator=scale*std::sqrt(v[i]+displaced*add[i])+1e-8;
                        high=-.001*lr*origin[i]-lr*m[i]/denominator;
                    }
                    const double ref=mode==Length ? low : high;
                    delta[i]=mode==Length ? high : low;
                    want+=ref*ref;
                    have+=delta[i]*delta[i];
                }
                target=mode==Global ? lr : std::sqrt(want);
                if (have==0) return 2;
                const double ratio=target/std::sqrt(have);
                for (int i=0;i<P;++i) w[i]=origin[i]+ratio*delta[i];
            }
            double size=0;
            for (int i=0;i<P;++i) {
                const double d=w[i]-origin[i];
                size+=d*d;
            }
            const double dist=std::sqrt(size);
            log[0]+=dist;
            if (h<=512) log[1]+=dist;
            log[2]=std::max(log[2],dist);
            if (target>=0) {
                log[3]+=target;
                log[4]=std::max(log[4],std::abs(dist-target));
            }
            if (h==1) log[5]=dist;
        }
        for (int a=0;a<arms;++a) std::memcpy(out+a*P,state+3*a*P,P*sizeof(double));
    }
    return 0;
}
