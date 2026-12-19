// Finite points on the same rank lines with shared prefix work.
#include "net.h"
template<bool record>
double runpoints(const float *w,const float *p,const int *data,int groups,float *hits){
    Net<float> net(w);
    F total{};
    for(int b=0;b<groups;b++){
        int k=data[3*b],m=data[3*b+1],n=data[3*b+2];
        for(int i=0;i<n;i++){
            auto get=[&](int j){return load(p+16*j);};
            F h[2][16],base[16]{};
            net.first(get(0),get(1),h[1]);
            for(int t=2;t<k;t++)net.step<8>(h[(t-1)&1],get(t),h[t&1]);
            for(int l=0;l<16;l++){
                F x=h[(k-1)&1][l];
                #pragma GCC unroll 16
                for(int j=0;j<16;j++)base[j]+=x*net.r[16*j+l];
            }
            for(int a=0;a<3;a++){
                F score{};
                for(int u=0;u<m;u++){
                    F x=get(16+a*m+u);
                    for(int j=0;j<16;j++)h[k&1][j]=_mm512_max_ps(base[j]+net.a[j]*x,F{});
                    for(int t=k+1;t<10;t++)net.step<8>(h[(t-1)&1],get(t),h[t&1]);
                    F pred=net.predict(h[1]);
                    score+=pred==get(10+a)?F{}+1.f:F{};
                }
                total+=get(13+a)*score;
                if constexpr(record){_mm512_storeu_ps(hits,score);hits+=16;}
            }
            p+=(16+3*m)*16;
        }
    }
    return _mm512_reduce_add_ps(total);
}
extern "C" double stagger(const float *w,const float *p,const int *data,int groups,float *hits){
    return hits?runpoints<true>(w,p,data,groups,hits):runpoints<false>(w,p,data,groups,hits);
}
extern "C" double lattice(const float *w,const float *p,int n){
    Net<float> net(w);
    F score{};
    for(int b=0;b<n;b+=16){
        F h[2][16];
        net.first(load(p+b),load(p+b+n),h[1]);
        for(int t=2;t<10;t++)net.step<8>(h[(t-1)&1],load(p+t*n+b),h[t&1]);
        score+=net.predict(h[1])==load(p+10*n+b)?load(p+11*n+b):F{};
    }
    return _mm512_reduce_add_ps(score);
}
