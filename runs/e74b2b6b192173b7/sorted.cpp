// Sort by sign(x0), x1/abs(x0) before seeing W. A second-step gate crosses at most once in each sign.
#include "direct.h"
#include <chrono>
using Clock = std::chrono::steady_clock;
struct Blocks : Net<float> {
    F columns[16],u{},v{};
    int last=-1, fallback=0, updates=0;
    explicit Blocks(const float *w):Net<float>(w) {
        for(int j=0;j<16;j++)
            for(int i=0;i<16;i++) columns[j][i]=r[16*i+j];
    }
    unsigned mask(float x,float y) const {
        return _mm512_cmp_ps_mask(load(z0[x>0])*x+load(a)*y,F{},_CMP_GT_OQ);
    }
    inline void update(unsigned mask,int sign) {
        int token=mask+(sign<<16);
        if(token==last) return;
        last=token; updates++;
        u=v=F{};
        while(mask) {
            int i=__builtin_ctz(mask);
            mask&=mask-1;
            u+=columns[i]*z0[sign][i];
            v+=columns[i]*a[i];
        }
    }
    template<int K>
    int known(const float *x,int n,float *out) {
        F sum{};
        for(int b=0;b<n;b+=16) {
            const float *p=x+b;
            F h[2][16],f=load(p),g=load(p+n),z=load(p+2*n);
            unsigned lo=mask(p[0],p[n]),hi=mask(p[15],p[n+15]);
            if((p[0]>0)!=(p[15]>0) || lo!=hi) {
                fallback++;
                first(f,g,h[1]);
                step<K>(h[1],z,h[0]);
            } else {
                update(lo,p[0]>0);
#pragma GCC unroll 16
                for(int i=0;i<16;i++)
                    h[0][i]=_mm512_max_ps(u[i]*f+v[i]*g+a[i]*z,F{});
            }
            for(int t=3;t<10;t++) step<K>(h[(t-1)&1],load(p+t*n),h[t&1]);
            F ans=predict(h[1]);
            if(out) _mm512_storeu_ps(out+b,ans);
            sum+=ans==load(p+10*n)?F{}+1.f:F{};
        }
        return int(_mm512_reduce_add_ps(sum));
    }
};
extern "C" long ordered(const double *w,const float *x,int n,int tile,float *out,int *info) {
    auto t=Clock::now();
    alignas(64) float f[432];
    for(int i=0;i<432;i++) f[i]=w[i];
    Blocks net(f);
    info[0]=tile==4?net.known<4>(x,n,out):net.known<8>(x,n,out);
    info[1]=net.fallback;
    info[2]=net.updates;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
