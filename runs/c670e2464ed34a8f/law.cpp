#include <algorithm>
#include <cmath>

// Angular integrals. beta is angle to the signed vertical axis on each side.
extern "C" void sectors(int n,int nodes,int bins,int per,int only, const int *laws,
    const double *table,const double *gl,const double *ab,const double *cent,
    const double *lam,double *out){
    for(int i=0;i<n;i++,ab+=2,cent+=2,lam+=2){
        const double *curve=table+12*bins*laws[i];
        for(int j=0;j<2;j++)for(int k=0;k<2;k++){
            const double s=(k==0?1.:-1.), c=cent[j]*s,d=ab[k];
            const double beta=std::atan2(1.,c), cut=std::atan2(1.,c+lam[j]/ab[1-k]);
            for(int l=0;l<2;l++,out+=6){
                if(only && !l)continue;
                const double top=l?cut:beta, length=l?cut:beta-cut;
                if(length<=0.)continue;
                const double a=l?d:ab[0]+ab[1], b=(l?lam[j]:0.)-c*a;
                double gc=0,gs=0,qcc=0,qcs=0,qss=0,ce=0;
                for(int m=0;m<nodes;m++){
                    double arg=top-length*gl[m],u=std::sin(arg),v=std::cos(arg);
                    double t=std::log1p(std::max(0.,a*v+b*u))*per;
                    int pos=std::min(int(t),bins-1);
                    double f=std::min(1.,t-pos);
                    const double *p=curve+pos*12;
                    auto lookup=[&](int i){return std::exp(((p[i]*f+p[i+1])*f+p[i+2])*f+p[i+3]);};
                    const double w=gl[nodes+m]*length, wg=w*lookup(0);
                    gc+=wg*u;
                    if(only)continue;
                    gs+=wg*v;
                    const double wq=w*lookup(4);
                    qcc+=wq*u*u;
                    qcs+=wq*u*v;
                    qss+=wq*v*v;
                    ce+=w*lookup(8);
                }
                out[0]=gc; out[1]=s*gs;
                out[2]=qcc; out[3]=s*qcs; out[4]=qss;
                out[5]=ce;
            }
        }
    }
}
