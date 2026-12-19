#pragma once
#include <immintrin.h>
using D=__m512d;
extern "C" D _ZGVeN8v_log(D),_ZGVeN8v_cbrt(D),_ZGVeN8v_exp(D),_ZGVeN8v_erfc(D);

inline D third8(D p){
    D a=_mm512_sqrt_pd(_mm512_sqrt_pd(_mm512_sqrt_pd(p)));
    D t=(p<.5)?a*(.62+.22*a*a*a):1.-_ZGVeN8v_cbrt((1.-p)/120.);
    for(int j=0;j<7;j++){
        D s=1.-t,v=t*t,h=v*v*v*t;
        t-=(h*t*(1.+s*(8.+36.*s))-p)/(360.*h*s*s);
    }
    return t;
}
// Acklam normal quantile, coefficients shared with the scalar parent.
inline D normal8(D p){
    D x=p-.5,u=x*x;
    D a=(((((-39.69683028665376*u+220.9460984245205)*u-275.9285104469687)*u+
        138.3577518672690)*u-30.66479806614716)*u+2.506628277459239);
    D b=(((((-54.47609879822406*u+161.5858368580409)*u-155.6989798598866)*u+
        66.80131188771972)*u-13.28068155288572)*u+1.);
    D y=x*a/b;
    D q=_mm512_min_pd(p,1.-p);
    if(_mm512_cmp_pd_mask(q,_mm512_set1_pd(.02425),_CMP_LT_OQ)){
        D t=_mm512_sqrt_pd(-2.*_ZGVeN8v_log(q));
        D c=(((((-.007784894002430293*t-.3223964580411365)*t-2.400758277161838)*t-
              2.549732539343734)*t+4.374664141464968)*t+2.938163982698783);
        D d=((((.007784695709041462*t+.3224671290700398)*t+2.445134137142996)*t+
              3.754408661907416)*t+1.);
        y=q<.02425 ? ((p<.5?c:-c)/d) : y;
    }
    return y;
}
inline void convert(double *u,int n,int L,Line *grid,const Pos *p,const int *order){
    for(int j=0;j<n;j+=8){
        auto load=[&](int k){return _mm512_loadu_pd(u+k*n+j);};
        D t=third8(load(0)),v=load(1);
        auto up=_mm512_cmpge_epi64_mask(_mm512_add_epi64(_mm512_set1_epi64(j),
            _mm512_setr_epi64(0,1,2,3,4,5,6,7)),_mm512_set1_epi64(L));
        D m=(1.-t)*_mm512_mask_sqrt_pd(v,up,v),q=_mm512_mask_blend_pd(up,1.-t,m);
        D s=-normal8(q),solo=normal8(_mm512_mask_blend_pd(up,1.-m,t));
        D top=_mm512_mask_blend_pd(up,solo,s);
        D z=(2.*top+s)/std::sqrt(10.),e=_ZGVeN8v_erfc(z);
        D scale=3*std::sqrt(M_PI/10)*_ZGVeN8v_exp(z*z)*e;
        D weight=scale*_ZGVeN8v_exp(-.5*s*s)/(std::sqrt(2*M_PI)*q);
        D inv=1./e;
        alignas(64) float low[7][8];
        for(int k=2;k<9;k++)_mm256_store_ps(low[k-2],_mm512_cvtpd_ps(normal8(t*load(k))));
        for(int h=0;h<std::min(8,n-j);h++){
            auto &loc=p[j+h];auto &line=grid[order[j+h]];auto &f=line.f;
            f.a=loc[0];f.b=loc[1];f.c=loc[2];f.up=(j+h)>=L;
            f.x[loc[0]]=f.x[loc[1]]=s[h];f.x[loc[2]]=solo[h];
            int r=0;
            for(int k=0;k<10;k++) if(k!=loc[0] && k!=loc[1] && k!=loc[2]) f.x[k]=low[r++][h];
            line.z=z[h];line.scale=scale[h];line.inv=inv[h];line.weight=weight[h];
        }
    }
}
