#include <cmath>
#include <cstring>
namespace {
using Train=void(*)(int,int,int,const double*,double*,double*,const int*);
constexpr int N=10, b=1024, limit=64;
struct State { double w[N],m[N],v[N]; };
}
// Causal speed control. The reference supplies distance, never direction.
extern "C" void match(Train train,int t,int steps,int n,const double *data,const int *config,
                      State *state,double *out,double *error,double *shadow,int length) {
    State old[limit];
    const int release[2*limit]={};
    for(int j=0;j<steps;j++,t++,data+=2*b,out+=n*N) {
        std::memcpy(old,state,n*sizeof(State));
        train(t,1,n,data,state->w,out,release);
        for(int a=0;a<n;a++) {
            int r=config[2*a],groups=config[2*a+1];
            if(groups<0) {
                // Retain the same gradient history with the other initial output pulse.
                if(t< -groups) for(int i=6;i<10;i++) {
                    double g=10.*(state[a].m[i]-.9*old[a].m[i]);
                    double &v=shadow[4*a+i-6];
                    v=.999*v+.001*g*g;
                    if(t+1== -groups) state[a].v[i]=v;
                }
                continue;
            }
            if(groups==0 || t>=length) continue;
            const int ends[]={0,2,6,10};
            for(int q=0;q<groups;q++) {
                int lo=ends[q],hi=groups==1 ? N : ends[q+1];
                double xx=0.,yy=0.,zz=0.;
                for(int i=lo;i<hi;i++) {
                    double x=state[a].w[i]-old[a].w[i],y=state[r].w[i]-old[r].w[i];
                    xx+=x*x;
                    yy+=y*y;
                }
                double mult=xx>0. ? std::sqrt(yy/xx) : 1.;
                for(int i=lo;i<hi;i++) {
                    double &w=state[a].w[i];
                    w=out[a*N+i]=old[a].w[i]+mult*(w-old[a].w[i]);
                    double z=w-old[a].w[i];
                    zz+=z*z;
                }
                *error=std::fmax(*error,std::abs(std::sqrt(zz)-std::sqrt(yy)));
            }
        }
    }
}
