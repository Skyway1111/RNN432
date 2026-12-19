#include "net.h"
extern "C" F _ZGVeN16v_erfcf(F);
namespace {
using V=__m512;
struct Y {
    V y[10],x;
    inline V at(V label) const {
        V a=y[0];
        #pragma GCC unroll 10
        for(int j=1;j<10;j++)a=label==float(j)?y[j]:a;
        return a;
    }
};
inline V qtail(V x){ return .5f*_ZGVeN16v_erfcf(-.7071067811865475f*(-x)); }
inline V between(const Y &a,const Y &b,V label) {
    V l=a.at(label),h=b.at(label);
    V lo{},hi=V{}+1;
    unsigned bad=0;
    #pragma GCC unroll 10
    for(int j=0;j<10;j++){
        V x=a.y[j]-l, y=b.y[j]-h;
        unsigned earlier=_mm512_cmp_ps_mask(label,V{}+float(j),_CMP_GT_OQ);
        unsigned left=_mm512_cmp_ps_mask(x,V{},_CMP_GT_OQ) | (earlier&_mm512_cmp_ps_mask(x,V{},_CMP_EQ_OQ));
        unsigned right=_mm512_cmp_ps_mask(y,V{},_CMP_GT_OQ) | (earlier&_mm512_cmp_ps_mask(y,V{},_CMP_EQ_OQ));
        bad|=left&right;
        V v=x*_mm512_maskz_rcp14_ps(left^right,x-y);
        lo=_mm512_mask_max_ps(lo,left,lo,v);
        hi=_mm512_mask_min_ps(hi,right,hi,v);
    }
    V s=qtail(a.x+lo*(b.x-a.x))-qtail(a.x+hi*(b.x-a.x));
    return _mm512_maskz_mov_ps(~bad,_mm512_max_ps(s,V{}));
}
inline void prefix(const Net<float>&net,const float *p,int k,V *base){
    V h[2][16];
    net.first(load(p),load(p+16),h[1]);
    for(int t=2;t<k;t++)net.step<8>(h[(t-1)&1],load(p+16*t),h[t&1]);
    #pragma GCC unroll 16
    for(int j=0;j<16;j++)base[j]=V{};
    #pragma GCC unroll 16
    for(int i=0;i<16;i++){
        V v=h[(k-1)&1][i];
        #pragma GCC unroll 16
        for(int j=0;j<16;j++)base[j]+=v*net.r[j*16+i];
    }
}
inline void predict(const Net<float> &net,const float *p,int k,const V *base,V x,Y &out){
    V h[2][16];
    #pragma GCC unroll 16
    for(int j=0;j<16;j++)h[k&1][j]=_mm512_max_ps(base[j]+net.a[j]*x,V{});
    for(int t=k+1;t<10;t++)net.step<8>(h[(t-1)&1],load(p+16*t),h[t&1]);
    out.x=x;
    #pragma GCC unroll 10
    for(int j=0;j<10;j++)out.y[j]=V{};
    #pragma GCC unroll 16
    for(int i=0;i<16;i++){
        #pragma GCC unroll 10
        for(int j=0;j<10;j++)out.y[j]+=h[1][i]*net.o[j*16+i];
    }
}
}
extern "C" double chord(const float *w,const float *p,const int *count,const int *n,int mode,float *out){
    Net<float> net(w);
    V sum{};
    int stride=16*(17+n[0]+n[1]+n[2]);
    for(int k=2;k<=9;k++)for(int b=0;b<count[k];b++,p+=stride){
        V base[16];
        prefix(net,p,k,base);
        Y y[3];
        const float *coord=p+16*16;
        predict(net,p,k,base,load(coord),y[0]);
        int l=0;
        for(int a=0;a<3;a++){
            V label=a==1?V{}+float(k):load(p+16*(a==0?11:10));
            V mass{}, coarse{};
            Y prev=y[l];
            for(int j=0;j<n[a];j++){
                coord+=16;
                predict(net,p,k,base,load(coord),y[l^1]);
                mass+=between(y[l],y[l^1],label);
                if(mode && (j&1)){
                    coarse+=between(prev,y[l^1],label);
                    prev=y[l^1];
                }
                l^=1;
            }
            V norm=load(p+16*15);
            sum+=mass*(load(p+16*(12+a))*norm);
            if(out) {
                _mm512_storeu_ps(out,mass*norm);out+=16;
                if(mode) {_mm512_storeu_ps(out,coarse*norm);out+=16;}
            }
        }
    }
    return _mm512_reduce_add_ps(sum);
}
