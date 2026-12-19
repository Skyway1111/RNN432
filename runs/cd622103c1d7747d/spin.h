#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "packed.h"

namespace {
using std::max;
using std::min;
constexpr unsigned READ=(1u<<10)-1;
constexpr int SETUP=2048, GEOM=850, TIE=2766, SHIFT=464;

inline unsigned ahead(V d,int q) {
    return (bits<_CMP_GT_OQ>(d) | (bits<_CMP_EQ_OQ>(d)&((1u<<q)-1))) & READ;
}
constexpr int address(int i,int j){
#if ROT == 1
    return (i+j)&15;
#elif ROT == 2
    return i^j;
#else
    return j;
#endif
}
template<int k>
inline V lane(V h) {
#if ROT == 1
    if constexpr (k==0) return h;
    return _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(h),_mm512_castps_si512(h),k));
#elif ROT == 2
    constexpr int x=k/4,y=k%4;
    if constexpr (x) h=_mm512_shuffle_f32x4(h,h,228^(x*85));
    if constexpr (y) h=_mm512_permute_ps(h,228^(y*85));
    return h;
#else
    return at(h,k);
#endif
}
template<int j>
inline void stripe(const V *w,V h,V &a,V &b,V &c,V &d) {
#ifdef WIDE
    a+=h[j]*w[j]; b+=h[j+1]*w[j+1]; c+=h[j+2]*w[j+2]; d+=h[j+3]*w[j+3];
#else
    a+=lane<j>(h)*w[j]; b+=lane<j+1>(h)*w[j+1];
    c+=lane<j+2>(h)*w[j+2]; d+=lane<j+3>(h)*w[j+3];
#endif
}
inline V apply(const V *w,V h,V a) {
    V b{},c{},d{};
    stripe<0>(w,h,a,b,c,d);stripe<4>(w,h,a,b,c,d);
    stripe<8>(w,h,a,b,c,d);stripe<12>(w,h,a,b,c,d);
    return (a+b)+(c+d);
}
struct Model {
    V a,r[16],o[16],initial[2];
    explicit Model(const double *w) {
        for(int i=0;i<16;i++){
            set(a,i,w[i]);
            for(int j=0;j<16;j++){
                int k=16*i+address(i,j);
                set(r[j],i,w[16+k]);
                set(o[j],i,i<10?w[272+k]:0.);
            }
        }
        initial[0]=apply(r,negative(a),V{});
        initial[1]=apply(r,relu(a),V{});
    }
    V start(T x,T y) const { return x*initial[x>0]+y*a; }
    V step(V z,T x) const { return apply(r,relu(z),x*a); }
};
struct Anchor {
    V pre[10],y;
    void reset(const Model &w,const Face &g){
        pre[1]=w.start(g.x[0],g.x[1]);
        for(int t=2;t<10;t++) pre[t]=w.step(pre[t-1],g.x[t]);
        y=apply(w.o,relu(pre[9]),V{});
    }
};
}
