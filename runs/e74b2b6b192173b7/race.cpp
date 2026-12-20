// Native single-query timers. The archive supplies Net, Generator and bench.
#include "direct.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <time.h>
extern "C" {
double strata(const double *, const float *, int);
double sweep_rivals(const double *, const float *, int, int, int *);
void layout(int, uint64_t, float *);
void sweep_refine(int, double, const double *, const double *, const double *, const double *,
                  const int *, long, double *, int);
double stagger(const float *, const float *, const int *, int, float *);
}
using Clock = std::chrono::steady_clock;
static inline long cpu() {
    timespec a;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
    return a.tv_sec * 1000000000L + a.tv_nsec;
}

// Box-Muller on the same open 23-bit lattice, reducing the angle before conversion to radians.
static inline void pair_fast(F a, F b, F &x, F &y) {
    F m = _mm512_getmant_ps(a, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    F e = _mm512_getexp_ps(a);
    auto high = m > 1.41421356237f;
    m = high ? .5f * m : m;
    e = high ? e + 1.f : e;
    F t = (m - 1.f) / (m + 1.f), u = t * t;
    F loga = e * .69314718056f + (2.f * t) * (1.f + u * (1.f/3 + u * (1.f/5 + u * (1.f/7 + u/9.f))));
    F radius = _mm512_sqrt_ps(-2.f * loga);
    F k = _mm512_roundscale_ps(b * 4.f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    F z = (b * 4.f - k) * 1.57079632679f, p = z * z;
    F s = z * (1.f + p * (-1.f/6 + p * (1.f/120 + p * (-1.f/5040 + p/362880.f))));
    F c = 1.f + p * (-.5f + p * (1.f/24 + p * (-1.f/720 + p * (1.f/40320 - p/3628800.f))));
    auto q = _mm512_cvttps_epi32(k);
    auto swap = _mm512_test_epi32_mask(q, _mm512_set1_epi32(1));
    F re = _mm512_mask_blend_ps(swap, c, s), im = _mm512_mask_blend_ps(swap, s, c);
    auto negx = _mm512_test_epi32_mask(_mm512_add_epi32(q, _mm512_set1_epi32(1)), _mm512_set1_epi32(2));
    auto negy = _mm512_test_epi32_mask(q, _mm512_set1_epi32(2));
    x = radius * _mm512_mask_sub_ps(re, negx, F{}, re);
    y = radius * _mm512_mask_sub_ps(im, negy, F{}, im);
}
extern "C" void check_pair(float *in, float *out, int n) {
    for (int j=0; j<n; j+=16) {
        F x, y;
        pair_fast(load(in+j), load(in+n+j), x, y);
        _mm512_storeu_ps(out+j, x);
        _mm512_storeu_ps(out+n+j, y);
    }
}
static inline void generate(Generator &rng, float *x, int n) {
    for (int j=0; j<10*n; j+=32) {
        F a = rng.u23(), b = rng.u23(), v, w;
        pair_fast(a,b,v,w);
        _mm512_storeu_ps(x+j, v);
        _mm512_storeu_ps(x+j+16, w);
    }
}
static inline F target(const float *x, int n) {
    F mx = load(x), run = F{}-float(INFINITY), i{}, j{};
#pragma GCC unroll 9
    for(int t=1; t<10; t++) {
        F v=load(x+t*n), pos=F{}+float(t);
        j=v>mx ? i : (v>run ? pos : j);
        run=v>mx ? mx : (v>run ? v : run);
        i=v>mx ? pos : i;
        mx=v>mx ? v : mx;
    }
    return j;
}
template<int K, bool Weighted=false, bool Record=false>
__attribute__((noipa)) float classify(const Net<float> &net, const float *x, int n, float *out=nullptr) {
    F hits{};
    for (int b=0; b<n; b+=16) {
        const float *a=x+b;
        F h[2][16];
        net.first(load(a),load(a+n),h[1]);
        for (int t=2;t<10;t++)
            net.step<K>(h[(t-1)&1],load(a+t*n),h[t&1]);
        F ans=net.predict(h[1]);
        if constexpr (Record) _mm512_storeu_ps(out+b,ans);
        F weight=Weighted ? load(a+11*n) : F{}+1.f;
        hits += ans==load(a+10*n) ? weight : F{};
    }
    return _mm512_reduce_add_ps(hits);
}
extern "C" void decisions(const float *w, const float *a, int n, float *z) {
    Net<float> net(w);
    classify<4,false,true>(net,a,n,z);
    classify<8,false,true>(net,a,n,z+n);
    classify<16,false,true>(net,a,n,z+2*n);
    for(int i=0;i<n;i+=16) _mm512_storeu_ps(z+3*n+i, target(a+i,n));
}
template<int K>
static double baseline(int mode, const float *w, float *x, int n, uint64_t *seed) {
    if (mode==0) return classify<K>(Net<float>(w),x,n);
    if (mode==1) return bench<float,K>(w,nullptr,n,seed);
    if (mode==2) return classify<K,true>(Net<float>(w),x,n);
    Generator rng;
    std::memcpy(&rng,seed,sizeof rng);
    if (mode==3 || mode==4) {
        if (mode==3) generate(rng,x,n); else rng.generate(x,n);
        for(int i=0;i<n;i+=16) _mm512_storeu_ps(x+10*n+i, target(x+i,n));
        std::memcpy(seed,&rng,sizeof rng);
        return n;
    }
    Net<float> net(w);
    int sum=0;
    constexpr int block=512;
    alignas(64) float buf[10*block];
    for (int i=0; i<n; i+=block) {
        int m=std::min(n-i,block);
        generate(rng,buf,m);
        sum+=net.classify<K,false>(buf,m,nullptr);
    }
    std::memcpy(seed,&rng,sizeof rng);
    return sum;
}
static double joint(const double *w, const double *x, int *idx, int n, int cap, double *z, bool details) {
    double r[256], o[160];
    for(int j=0;j<16;j++) {
        for(int i=0;i<16;i++) r[j*16+i]=w[16+i*16+j];
        for(int i=0;i<10;i++) o[j*10+i]=w[272+i*16+j];
    }
    std::vector<double> out(n*8);
    long setup=24000+720*n;
    sweep_refine(n,5.5,w,r,o,x,idx,cap-setup,out.data(),0);
    double sum=0;
    int m=0;
    for(;m<n && out[8*m+3];m++) {
        auto *v=out.data()+8*m;
        sum+=v[0]+v[1]+v[2];
        if(details) {setup+=v[3]; z[6]+=v[4]; z[7]+=v[5]; z[8]+=v[6]; z[9]+=v[7];}
    }
    z[4]=setup;
    z[5]=m;
    return sum/m;
}
extern "C" void measure(int mode, int tile, const double *w, void *geometry, int *id, int n, int cap,
                        uint64_t *state, uint64_t key, int reps, double *z) {
    float *x=static_cast<float *>(geometry);
    double ans=0;
    long begin=cpu();
    unsigned aux;
    uint64_t start=__rdtscp(&aux);
    auto t=Clock::now();
    for(int b=0;b<reps;b++) {
        if(mode<6 || mode==12) {
            alignas(64) float weights[432];
            for(int i=0;i<432;i++) weights[i]=w[i];
            if(mode==12) ans+=stagger(weights,x,id,n,nullptr);
            else if(tile==4) ans+=baseline<4>(mode,weights,x,n,state);
            else if(tile==8) ans+=baseline<8>(mode,weights,x,n,state);
            else ans+=baseline<16>(mode,weights,x,n,state);
        } else if(mode==6) ans+=strata(w,x,n);
        else if(mode==7 || mode==8 || mode==13) {
            std::vector<float> grid;
            if(mode==8) {
                grid.resize(21*n);
                layout(n/110,key,grid.data());
                x=grid.data();
            }
            if(mode==13) { layout(n/110,key,x); continue; }
            int stats[2];
            ans+=sweep_rivals(w,x,n,cap,stats);
            z[4]=stats[0]; z[5]=stats[1];
        } else if(mode==9 || mode==10) ans+=joint(w,static_cast<double *>(geometry),id,n,cap,z,mode==10);
        else if(mode==11) {
            // Raw resident-file alternative with an empty grid cache. The file is in the OS page cache.
            std::vector<float> raw(cap);
            FILE *f=std::fopen(static_cast<const char *>(geometry),"rb");
            if(!f || std::fread(raw.data(),4,cap,f)!=size_t(cap)) std::abort();
            std::fclose(f);
            ans+=strata(w,raw.data(),n);
        } else if(mode==14) {
            // Read a raw all-rivals grid with the same loop and allocator.
            std::vector<float> raw(n*21);
            FILE *f=std::fopen(static_cast<const char *>(geometry),"rb");
            if(!f || std::fread(raw.data(),4,n*21,f)!=size_t(n*21)) std::abort();
            std::fclose(f);
            int stats[2];
            ans+=sweep_rivals(w,raw.data(),n,cap,stats);
        }
    }
    z[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
    z[1]=__rdtscp(&aux)-start;
    z[2]=cpu()-begin;
    z[3]=ans/reps;
    z[10]=aux;
}
