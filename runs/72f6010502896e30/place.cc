#include "line.h"
#include <old/place.cc>
#include "vect.h"

namespace {
inline D fourth8(D u){
    // Three Halley steps on the shorter tail of Beta(7,4).
    constexpr double cut=176./1024;
    auto low=u<cut;
    D p=low?u:1.-u;
    D k=low?D{}+7.:D{}+4.;
    D s=_ZGVeN8v_exp(_ZGVeN8v_log(p/(low?D{}+120.:D{}+210.))/k);
    D end=low?D{}+std::pow(cut/120.,1./7.):D{}+std::pow((1.-cut)/210.,.25);
    D a=(10.-k)/(k+1.),b=(.5-end-a*end*end)/(end*end*end);
    D t=s*(1.+s*(a+s*b));
    for(int iter=0;iter<3;iter++){
        D q=1.-t,t3=t*t*t,q3=q*q*q;
        D f=low?t*t3*t3*(1.+q*(7.+q*(28.+84.*q))):
             t*t3*(1.+q*(4.+q*(10.+q*(20.+q*(35.+q*(56.+84.*q))))));
        D denom=840.*t3*q3*(low?t3:q3);
        D h=(f-p)/denom;
        t-=h/(1.-.5*h*((k-1.)/t-(10.-k)/q));
    }
    return low?t:1.-t;
}
void roles(int n, int *idx) {
    int j=0;
    for(int h=0;h<n;h++){
        for(int a=0;a<10;a++)for(int b=a+1;b<10;b++)for(int k=b+1;k<10;k++){
            bool half=k<5?(((a+1)%5==b || (a+1)%5==k)+((b+1)%5==a || (b+1)%5==k)
                             +((k+1)%5==a || (k+1)%5==b)==1):(b-a==1||b-a==4);
            if(k<6 && half!=bool(h%2))continue;
            bool sign=(b-a)*2<k||((b-a)*2==k&&a%2==0);
            sign^=(h/(k>5?1:2))&1;
            idx[3*j]=sign?a:b;idx[3*j+1]=sign?b:a;idx[3*j+2]=k;j++;
        }
    }
    if(j!=110*n)__builtin_trap();
}
// Full Cartesian coverage of the first D,Z,F bits within each fixed placement.
void rule(Order& rng,int count,int height,int stride,const int *positions,double *u,int mode) {
    int depth=__builtin_ctz(height);
    int width[10]={1,1,1,1,1,1,1,1,1,1};
    constexpr int order[3][8]={{1,2,1,0,2,0,1,2},{1,0,1,2,0,1,2,0},{1,2,0,1,2,3,4,5}};
    if(mode<3)for(int j=0;j<depth;j++)width[order[mode][j]]*=2;
    int n=height*count;
    std::vector<int> loc(n),tmp(std::max(count,height)),cells(n);
    for(int c=0;c<count;c++){
        for(int i=0;i<height;i++)loc[c*height+i]=positions[c]+i*stride;
        rng.permute(loc.data()+c*height,height);
    }
    int step=1;
    for(int k=0;k<10;k++){
        int w=width[k],fine=height/w;
        for(int c=0;c<count;c++){
            for(int a=0;a<w;a++){
                int offset=c*height;
                for(int j=0;j<fine;j++){
                    int t=j%step+(j/step*w+a)*step;
                    tmp[j]=loc[offset+t];
                }
                rng.permute(tmp.data(),fine);
                for(int j=0;j<fine;j++)cells[(a*fine+j)*count+c]=tmp[j];
            }
        }
        for(int j=0;j<height;j++){
            int *set=cells.data()+j*count;
            rng.permute(set,count);
            for(int p=0;p<count;p++){
                double jitter=(uint32_t(rng.next())+.5)*0x1p-32;
                u[set[p]]=(j*count+p+jitter)/n;
            }
        }
        u+=110*(n/(stride==440?10:100));
        step*=w;
    }
}
}
namespace {
void construct(int n,uint64_t seed,int mode,double high,double upper,float *rows,double *audit){
    int m=110*n;
    std::vector<int> idx(3*m),perm(m);
    std::vector<double> u(10*m+8,.5),f(m+8),p(m+8),d(m+8),w(m+8);
    roles(n,idx.data());
    Order rng{seed};
    for(int early=1;early>=0;early--){
        int period=early?4:2,span=early?10:100,count=std::min(period,n)*span;
        std::vector<int> pos(count);
        int h=0;
        for(int t=0;t<std::min(period,n);t++){
            for(int j=0;j<span;j++)pos[h++]=110*t+j+(early?0:10);
        }
        rule(rng,count,std::max(1,n/period),110*period,pos.data(),u.data(),mode%4);
    }
    if(audit)std::copy_n(u.data(),m*10,audit);
    std::iota(perm.begin(),perm.end(),0);
    for(int i=0;i<m;i+=110)rng.permute(perm.data()+i,110);
    for(int i=0;i<m;i+=8){
        auto read=[&](int j){return _mm512_loadu_pd(u.data()+m*j+i);};
        D z=fourth8(read(0)),a=read(1),b=read(2);
        D g=_mm512_sqrt_pd(a),h=_mm512_sqrt_pd(_mm512_sqrt_pd(_mm512_sqrt_pd(b)));
        if(mode/4==1)g=_mm512_sqrt_pd(_mm512_sqrt_pd(a))/ _mm512_sqrt_pd(_mm512_sqrt_pd(_mm512_sqrt_pd(a)))*_mm512_sqrt_pd(_mm512_sqrt_pd(a));
        if(mode/4==2)h=D{}+1.;
        if(mode/4==3){h=D{}+1.;g=D{}+1.;}
        D e=_mm512_sqrt_pd(1.-b*h),dd=e*a*g;
        _mm512_storeu_pd(f.data()+i,z);
        _mm512_storeu_pd(p.data()+i,1.-e);
        _mm512_storeu_pd(d.data()+i,dd);
        _mm512_storeu_pd(w.data()+i,h*g);
        alignas(64) double val[9][8];
        _mm512_store_pd(val[0],normal8(z*upper));
        _mm512_store_pd(val[1],normal8((z+(1.-z)*(1.-e+dd))*upper));
        _mm512_store_pd(val[2],normal8((z+(1.-z)*(1.-e))*upper));
        for(int j=0;j<6;j++)_mm512_store_pd(val[3+j],normal8(z*upper*read(3+j)));
        for(int r=0;r<8 && i+r<m;r++){
            int t=i+r;auto *g=rows+21*perm[t];auto *id=idx.data()+3*t;
            int a=id[0],b=id[1],k=id[2];
            g[a]=val[1][r];g[b]=val[2][r];g[k]=val[0][r];
            g[10]=a;g[11]=b;g[12]=k;g[13]=high;
            int rank=std::min(6,int(u[9*m+t]*7)),j=0;
            for(int l=0;l<10;l++)if(l!=a && l!=b && l!=k){
                g[l]=val[j==rank?0:3+j-(j>rank)][r];j++;
            }
            g[14]=1./((1.-f[t])*upper);
            g[18]=p[t];g[19]=d[t];g[20]=1.-p[t]-d[t];
            if(k<6)w[t]*=2;
        }
    }
    double norm=std::accumulate(w.begin(),w.begin()+m,0.);
    double pair[100]={},target[10]={};
    auto fill=[&](int t,int g){
        int *id=idx.data()+3*t;
        int goal=id[g==0?1:g==1?2:0];
        return 10*id[g<2?0:2]+goal;
    };
    for(int t=0;t<m;t++)for(int j=0;j<3;j++){
        float *r=rows+21*perm[t];
        pair[fill(t,j)]+=w[t]*r[18+j];
    }
    for(int t=0;t<m;t++)for(int j=0;j<3;j++){
        float *r=rows+21*perm[t];
        int ix=fill(t,j);
        double v=w[t]/(pair[ix]+norm*2/(90*n));
        r[15+j]=v;
        target[ix%10]+=v*r[18+j];
    }
    for(int t=0;t<m;t++)for(int j=0;j<3;j++){
        float *r=rows+21*perm[t];
        r[15+j]/=10*target[fill(t,j)%10];
    }
    if(audit)for(int t=0;t<m;t++)audit[10*m+t]=perm[t];
}
}
extern "C" void layout(int n,uint64_t seed,int mode,double high,double upper,float *rows,double *audit){
    construct(n,seed,mode,high,upper,rows,audit);
}
