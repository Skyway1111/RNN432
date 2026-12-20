// Same batches, order and AdamW as az.learner with optional denominator floor.
#include <algorithm>
#include <cmath>
constexpr int D=16, N=10, P=432;
using Step = void(*)(float*,int,int,int,const float*);

extern "C" void trace(Step advance, float *state, int t, int count, const float *x, int n,
                      int *first, float *stats, int k, float floor2) {
    constexpr int H=D*D;
    float before[H];
    float *param=state, *mom=state+P+D, *var=state+2*P+D;
    for(int s=0;s<count;s++,x+=N*n) {
        std::copy_n(mom,H,before);
        float old=k>=0 ? param[D+k] : 0;
        advance(state,t+s,1,n,x);
        if(k>=0 && var[k]<floor2) {
            int u=t+s;
            float lr=.01*std::min(u/16384.,1.)*std::max(std::pow(.01,2.*u/1048576.),.01);
            float eta=lr/(1.-std::pow(.9,u+1));
            float scale=1./std::sqrt(1.-std::pow(.999,u+1));
            param[D+k]=(1-.001f*lr)*old-eta*mom[k]/(std::sqrt(floor2)*scale+1.e-8f);
        }

        for(int j=0;j<H;j++) {
            if(param[D+j]<-3 && first[j]==0) first[j]=t+s+1;
            float a=before[j]+10.f*(mom[j]-before[j]);
            float m=mom[j], v=var[j];
            float b=m/(std::sqrt(v)+1.e-8f);
            stats[j]+=a;
            stats[j+H]+=std::abs(a);
            stats[j+2*H]+=a*a;
            stats[j+3*H]+=b;
            stats[j+4*H]+=std::abs(b);
            stats[j+5*H]+=m;
            stats[j+6*H]+=a>0;
        }
    }
}
