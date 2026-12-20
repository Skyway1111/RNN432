// Exploratory stronger iid control. Precompute the third recurrent product by sign and second-step gate bin.
#include "direct.h"
#include <chrono>
#include "rng.h"

struct Fold : Net<float> {
    alignas(64) float p[16][32], q[16][32], right[2][16];
    explicit Fold(const float *w):Net<float>(w) {
        for(int s=0;s<2;s++) {
            int order[16], count=0;
            double threshold[16];
            for(int i=0;i<16;i++) if(a[i]!=0) {
                int k=count++;
                double t=(s ? -1.:1.)*z0[s][i]/a[i];
                while(k && threshold[k-1]>t) {
                    threshold[k]=threshold[k-1]; order[k]=order[k-1]; --k;
                }
                threshold[k]=t; order[k]=i;
            }
            for(int j=0;j<16;j++) {
                double u=0,v=0;
                for(int i=0;i<16;i++)
                    if(a[i]<0 || (a[i]==0 && z0[s][i]*(s ? 1.f:-1.f)>0)) {
                        u+=double(z0[s][i])*r[16*j+i];
                        v+=double(a[i])*r[16*j+i];
                    }
                for(int k=0;k<16;k++) {
                    p[j][16*s+k]=u;
                    q[j][16*s+k]=v;
                    if(k<count) {
                        int i=order[k];
                        double delta=a[i]>0 ? r[16*j+i]:-r[16*j+i];
                        u+=z0[s][i]*delta; v+=a[i]*delta;
                    }
                }
                right[s][j]=u;
            }
        }
    }
    void folded(F x,F y,F z,F *out) const {
        auto positive=_mm512_cmp_ps_mask(x,F{},_CMP_GT_OQ);
        U count[4]{};
        for(int i=0;i<16;i++) {
            F u=x*_mm512_mask_blend_ps(positive,F{}+z0[0][i],F{}+z0[1][i])+y*a[i];
            auto mask=_mm512_cmp_ps_mask(u,F{},_CMP_GT_OQ);
            if(a[i]<0) mask=~mask;
            if(a[i]!=0) count[i%4]=_mm512_mask_add_epi32(count[i%4],mask,count[i%4],_mm512_set1_epi32(1));
        }
        U bin=count[0]+count[1]+count[2]+count[3];
        auto end=_mm512_cmpeq_epi32_mask(bin,_mm512_set1_epi32(16));
        U index=_mm512_mask_add_epi32(bin,positive,bin,_mm512_set1_epi32(16));
#pragma GCC unroll 16
        for(int j=0;j<16;j++) {
            F a0=_mm512_permutex2var_ps(load(p[j]),index,load(p[j]+16));
            F b0=_mm512_permutex2var_ps(load(q[j]),index,load(q[j]+16));
            F last=_mm512_mask_blend_ps(positive,F{}+right[0][j],F{}+right[1][j]);
            a0=_mm512_mask_mov_ps(a0,end,last);
            b0=_mm512_mask_mov_ps(b0,end,F{}+z0[1][j]);
            out[j]=_mm512_max_ps(a0*x+b0*y+z*a[j],F{});
        }
    }
    template<int K,bool New>
    int score(const float *x,int n,float *ans) const {
        F hits{};
        for(int b=0;b<n;b+=16) {
            const float *v=x+b;
            F h[2][16];
            folded(load(v),load(v+n),load(v+2*n),h[0]);
            for(int t=3;t<10;t++) step<K>(h[(t-1)&1],load(v+t*n),h[t&1]);
            F y=predict(h[1]);
            hits+=y==(New?target(v,n):load(v+10*n)) ? F{}+1.f : F{};
            if(ans) _mm512_storeu_ps(ans+b,y);
        }
        return int(_mm512_reduce_add_ps(hits));
    }
};
extern "C" long folded(const double *w,const float *a,int n,int tile,uint64_t *s,float *out,int *result) {
    using Clock=std::chrono::steady_clock;
    auto t=Clock::now();
    alignas(64) float w32[432];
    for(int i=0;i<432;i++) w32[i]=w[i];
    Fold net(w32);
    int hits=0;
    if(a) hits=tile==4?net.score<4,false>(a,n,out):net.score<8,false>(a,n,out);
    else {
        alignas(64) float x[10*512];
        Generator gen;
        std::memcpy(&gen,s,sizeof gen);
        for(int i=0;i<n;i+=512) {
            int m=std::min(n-i,512);
            generate(gen,x,m);
            hits+=tile==4?net.score<4,true>(x,m,nullptr):net.score<8,true>(x,m,nullptr);
        }
        std::memcpy(s,&gen,sizeof gen);
    }
    *result=hits;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
