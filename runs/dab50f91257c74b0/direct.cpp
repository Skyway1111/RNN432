// Direct CPU competitors. Each SIMD lane is a distinct input.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

#ifdef __AVX512F__
using U = __m512i;
using D = __m512d;
using F = __m512;
extern "C" D _ZGVeN8v_log(D), _ZGVeN8v_sin(D), _ZGVeN8v_cos(D);
extern "C" F _ZGVeN16v_logf(F), _ZGVeN16v_sinf(F), _ZGVeN16v_cosf(F);

// Eight independent states of Blackman and Vigna's public-domain xoshiro256++ 1.0.
// https://prng.di.unimi.it/xoshiro256plusplus.c
struct Generator {
    U a, b, c, d;
    inline U next() {
        U r = _mm512_add_epi64(_mm512_rol_epi64(_mm512_add_epi64(a,d),23),a);
        U t = _mm512_slli_epi64(b,17);
        c ^= a; d ^= b; b ^= c; a ^= d;
        c ^= t;
        d = _mm512_rol_epi64(d,45);
        return r;
    }
    inline D u52() {
        return (_mm512_cvtepu64_pd(_mm512_srli_epi64(next(),12)) + .5)*0x1p-52;
    }
    inline F u23() {
        return (_mm512_cvtepu32_ps(_mm512_srli_epi32(next(),9)) + .5f)*0x1p-23f;
    }
    void generate(double *x, int n) {
        for (int j=0; j<10*n; j+=16) {
            D rho = _mm512_sqrt_pd(-2.*_ZGVeN8v_log(u52()));
            D angle = u52()*6.283185307179586;
            _mm512_storeu_pd(x+j,rho*_ZGVeN8v_cos(angle));
            _mm512_storeu_pd(x+j+8,rho*_ZGVeN8v_sin(angle));
        }
    }
    void generate(float *x, int n) {
        for (int j=0; j<10*n; j+=32) {
            F rho = _mm512_sqrt_ps(-2.f*_ZGVeN16v_logf(u23()));
            F angle = u23()*6.283185307179586f;
            _mm512_storeu_ps(x+j,rho*_ZGVeN16v_cosf(angle));
            _mm512_storeu_ps(x+j+16,rho*_ZGVeN16v_sinf(angle));
        }
    }
};
#else
using U = __m256i;
using D = __m256d;
using F = __m256;
extern "C" D _ZGVdN4v_log(D), _ZGVdN4v_sin(D), _ZGVdN4v_cos(D);

// Same stream in groups of four lanes for the AVX2 sensitivity.
struct Generator {
    U a,b,c,d;
    template<int k> static inline U rol(U x) {
        return _mm256_slli_epi64(x,k)|_mm256_srli_epi64(x,64-k);
    }
    inline D u52() {
        U r=_mm256_add_epi64(rol<23>(_mm256_add_epi64(a,d)),a);
        U t=_mm256_slli_epi64(b,17);
        c^=a; d^=b; b^=c; a^=d;
        c^=t; d=rol<45>(d);
        D x=_mm256_castsi256_pd(_mm256_srli_epi64(r,12)|_mm256_set1_epi64x(0x3ff0000000000000LL));
        return (x-1.)+0x1p-53;
    }
    void generate(double *x,int n) {
        for (int i=0;i<10*n;i+=8) {
            D r=_mm256_sqrt_pd(-2.*_ZGVdN4v_log(u52()));
            D a=u52()*6.283185307179586;
            _mm256_storeu_pd(x+i,r*_ZGVdN4v_cos(a));
            _mm256_storeu_pd(x+i+4,r*_ZGVdN4v_sin(a));
        }
    }
};
#endif

template<class T> using Vec = std::conditional_t<std::is_same_v<T,double>,D,F>;
template<class T> constexpr int B = sizeof(D)/sizeof(T);

template<class T> inline Vec<T> load(const T *p) {
    Vec<T> x;
    std::memcpy(&x,p,sizeof(x));
    return x;
}

template<class T>
struct Net {
    const T *a, *r, *o;
    T z0[2][16]{};
    explicit Net(const T *w):a(w),r(w+16),o(w+272) {
        for (int j=0; j<16; ++j)
            for (int k=0;k<16;++k)
                z0[a[k]>0][j]+=a[k]*r[16*j+k];
    }
    using V = Vec<T>;
    inline void first(V x, V y, V *h) const {
        for (int j=0; j<16; ++j) {
            V z=x*(x>0 ? V{}+z0[1][j] : V{}+z0[0][j])+y*a[j];
            h[j]=z>0 ? z : V{};
        }
    }
    template<int K> inline void step(const V *h, V x, V *next) const {
        for (int j=0;j<16;j+=K) {
            V z[K];
            #pragma GCC unroll 16
            for (int i=0;i<K;++i) z[i]=a[j+i]*x;
            #pragma GCC unroll 16
            for (int k=0;k<16;++k) {
                #pragma GCC unroll 16
                for (int i=0;i<K;++i) z[i]+=r[(j+i)*16+k]*h[k];
            }
            #pragma GCC unroll 16
            for (int i=0;i<K;++i) next[j+i]=z[i]>0 ? z[i] : V{};
        }
    }
    inline V predict(const V *h) const {
        V z[10]{};
        #pragma GCC unroll 16
        for (int k=0;k<16;++k) {
            #pragma GCC unroll 10
            for (int i=0;i<10;++i) z[i]+=o[i*16+k]*h[k];
        }
        V best=z[0], p{};
        for (int i=1;i<10;++i) {
            p=z[i]>best ? V{}+T(i) : p;
            best=z[i]>best ? z[i] : best;
        }
        return p;
    }
    template<int K, bool Record> int classify(const T *x, int n, int32_t *out) const {
        V total{};
        for (int b=0;b<n;b+=B<T>) {
            auto at=[&](int j){return load(x+j*n+b);};
            V h[2][16], cost=V{}+T(160);
            first(at(0),at(1),h[1]);
            for (int t=2;t<10;++t) {
                if constexpr (Record) {
                    for (int j=0;j<16;++j)
                        cost+=h[(t-1)&1][j]>0 ? V{}+T(16) : V{};
                }
                step<K>(h[(t-1)&1],at(t),h[t&1]);
            }
            V p=predict(h[1]);
            V mx=at(0), run=V{}-T(INFINITY), th=run;
            V i{}, j{}, k{};
            for (int t=1;t<10;++t) {
                V v=at(t), pos=V{}+T(t);
                if constexpr (Record) {
                    k=v>run ? j : (v>th ? pos : k);
                    th=v>run ? run : (v>th ? v : th);
                }
                j=v>mx ? i : (v>run ? pos : j);
                run=v>mx ? mx : (v>run ? v : run);
                i=v>mx ? pos : i;
                mx=v>mx ? v : mx;
            }
            total+=p==j ? V{}+T(1) : V{};
            if constexpr (Record) {
                for (int r=0;r<16;++r) cost+=h[1][r]>0 ? V{}+T(10) : V{};
                for (int l=0;l<B<T>;++l) {
                    out[b+l]=int(p[l]);
                    out[n+b+l]=int(j[l]);
                    out[2*n+b+l]=int(100*i[l]+10*j[l]+k[l]);
                    out[3*n+b+l]=int(cost[l]);
                }
            }
        }
        int hits=0;
        for(int k=0;k<B<T>;++k) hits+=int(total[k]);
        return hits;
    }
};

template<class T, int K> int bench(const T *w, const T *bank, int n, uint64_t *seed) {
    Net<T> net(w);
    if(bank) return net.template classify<K,false>(bank,n,nullptr);
    Generator rng;
    std::memcpy(&rng,seed,sizeof rng);
    int hits=0;
    constexpr int chunk=1024;
    alignas(64) T x[10*chunk];
    for (int i=0;i<n;i+=chunk) {
        int m=std::min(n-i,chunk);
        rng.generate(x,m);
        hits+=net.template classify<K,false>(x,m,nullptr);
    }
    std::memcpy(seed,&rng,sizeof rng);
    return hits;
}

extern "C" int speed(const void *w,const void *x,int n,uint64_t *s,int f,int k) {
#define ONE(T,K) return bench<T,K>((const T*)w,(const T*)x,n,s)
#ifdef __AVX512F__
    if(f) {
        if(k==1) ONE(float,1);
        if(k==4) ONE(float,4);
        if(k==8) ONE(float,8);
        ONE(float,16);
    }
#else
    if(f) return -1;
#endif
    if(k==1) ONE(double,1);
    if(k==4) ONE(double,4);
    if(k==8) ONE(double,8);
    ONE(double,16);
}
extern "C" int audit(const double *w,const double *x,int n,int32_t *out) {
    return Net<double>(w).classify<8,true>(x,n,out);
}
extern "C" void gaussian(uint64_t *s,double *x,int n) {
    Generator rng;
    std::memcpy(&rng,s,sizeof rng);
    rng.generate(x,n);
    std::memcpy(s,&rng,sizeof rng);
}

#ifdef __AVX512F__
// Same line, finite node control. Reuse the prefix before the incoming leader.
template<bool Charge>
static double points(const double *w, const double *data, int n, int k, int m, int *cost) {
    Net<double> net(w);
    D answer{};
    for (int b=0;b<n;b+=8) {
        auto at=[&](int j){return load(data+j*n+b);};
        D p[2][16], base[16]{}, used{};
        net.first(at(0),at(1),p[1]);
        for (int j=2;j<k;++j) {
            if constexpr (Charge) for (D v:p[(j-1)&1]) used+=v>0 ? D{}+16. : D{};
            net.step<8>(p[(j-1)&1],at(j),p[j&1]);
        }
        for (int a=0;a<16;++a) {
            D v=p[(k-1)&1][a];
            if constexpr (Charge) used+=v>0 ? D{}+16. : D{};
            #pragma GCC unroll 16
            for (int j=0;j<16;++j) base[j]+=net.r[j*16+a]*v;
        }
        for (int j=0;j<m;++j) {
            D x=at(16+j);
            for(int a=0;a<16;++a) {
                D z=base[a]+net.a[a]*x;
                p[k&1][a]=z>0 ? z : D{};
            }
            for(int u=k+1;u<10;++u) {
                if constexpr (Charge) for (D v:p[(u-1)&1]) used+=v>0 ? D{}+16. : D{};
                net.step<8>(p[(u-1)&1],at(u),p[u&1]);
            }
            if constexpr (Charge) for (D v:p[1]) used+=v>0 ? D{}+10. : D{};
            int g=j/(m/3);
            D win=net.predict(p[1]);
            answer+=win==at(10+g) ? at(13+g) : D{};
        }
        if constexpr (Charge) for (int a=0;a<8;++a) cost[b+a]=int(used[a]);
    }
    return _mm512_reduce_add_pd(answer);
}
extern "C" double finite_nodes(const double *w,const double *x,int n,int k,int m,int *cost) {
    return cost ? points<true>(w,x,n,k,m,cost) : points<false>(w,x,n,k,m,cost);
}
#endif
