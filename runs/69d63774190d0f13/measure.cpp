// SIMD recurrence based on az/panel.cpp. Double, first-index ties, population denominators.
#include <algorithm>
#include <cmath>
#include <vector>

using std::max;
using std::min;
extern "C" void measure(int arms, int n, int q, const double *weights, const double *x, double *out) {
    constexpr int B=32;
    int size=n+4*q;
    std::vector<int> first(size), second(size), old(size), base(n);
    int nh=0,ni=0;
    for(int i=0;i<size;++i){
        int a=0,b=1;
        if(x[size+i]>x[i]) std::swap(a,b);
        for(int t=2;t<9;++t){
            if(x[t*size+i]>x[a*size+i]) {b=a;a=t;}
            else if(x[t*size+i]>x[b*size+i]) b=t;
        }
        double X=x[9*size+i];
        old[i]=a;
        if(X>x[a*size+i]){b=a;a=9;}
        else if(X>x[b*size+i]) b=9;
        first[i]=a;
        second[i]=b;
        if(i<n) {nh+=a==9;ni+=b==9;}
    }
    for(int model=0;model<arms;++model) {
        const double *w=weights+432*model;
        double *s=out+model*42;
        bool joint=true,pair=true;
        double D=0;
        for(int row=0;row<size;row+=B) {
            alignas(64) double h[2][16][B],z[10][B],drive[16][B];
            for(int k=0;k<16;++k)
                for(int i=0;i<B;++i) h[0][k][i]=max(0.,x[row+i]*w[k]);
            for(int t=1;t<=10;++t){
                auto prev=h[1-(t&1)];
                auto curr=t==10?z:h[t&1];
                const double *mat=w+(t==10?272:16);
                for(int k=0;k<(t==10?10:16);++k){
                    alignas(64) double u[B]={};
                    for(int l=0;l<16;++l) {
                        #pragma omp simd
                        for(int i=0;i<B;++i) u[i]+=prev[l][i]*mat[k*16+l];
                    }
                    if(t==9 && row>=n) std::copy(u,u+B,drive[k]);
                    #pragma omp simd
                    for(int i=0;i<B;++i) curr[k][i]=t==10?u[i]:max(0.,u[i]+x[t*size+row+i]*w[k]);
                }
            }
            for(int i=0;i<B;++i){
                int r=row+i, m=first[r], y=second[r];
                bool H=m==9,I=y==9;
                if(r>=n) {
                    int alt=H?second[r+1]:old[r];
                    double d=z[y][i]-z[alt][i];
                    D+=.25*d;
                    pair &= d>0;
                    for(int k=0;k<10;++k) if(k!=y) joint&=z[y][i]>z[k][i];
                    if(r%4==3){
                        // At a zero-overlap quartet direct score subtraction can invent a sign.
                        double signedOverlap=0;
                        int a=second[r-3],b=second[r-2];
                        for(int k=0;k<16;++k){
                            double u=drive[k][i-3],v=drive[k][i-1];
                            double p=-w[k]*x[9*size+r-3],t=-w[k]*x[9*size+r-2];
                            double length=max(0.,min(max(u,v),max(p,t))-max(min(u,v),min(p,t)));
                            signedOverlap+=(w[272+a*16+k]-w[272+b*16+k])*((u-v)*w[k]>0?length:-length);
                        }
                        s[30]+=joint; s[31]+=pair; s[32]+=signedOverlap>0; s[33]+=D; s[34]+=D*D;
                        joint=true;pair=true;D=0;
                    }
                    continue;
                }
                int top=0,low=0;
                double best=z[0][i],snd=-HUGE_VAL,sum=z[0][i];
                for(int k=1;k<10;++k){
                    double v=z[k][i];
                    sum+=v;
                    if(v>best) {snd=best;best=v;top=k;}
                    else snd=max(snd,v);
                    if(v<z[low][i]) low=k;
                }
                double L=(sum-10*z[9][i])/9, M=(sum-10*z[m][i])/9, V=0, expSum=0;
                for(int k=0;k<10;++k){
                    double diff=z[k][i]-sum*.1;
                    V+=diff*diff*.1;
                    expSum+=std::exp(z[k][i]-best);
                }
                double ce=(best-z[y][i])+std::log(expSum),gap=best-snd;
                bool hit=top==y;
                if(!model) base[r]=top;
                bool changed=top!=base[r], was=base[r]==y;
                s[0]+=hit; s[1]+=ce; s[2]=max(s[2],ce); s[3]+=gap*gap;
                s[4]+=V; s[5]+=changed; s[6]+=hit && !was; s[7]+=was && !hit;
                s[8]+=changed && !hit && !was; s[9]+=top==9;
                if(H){
                    s[10]+=L*L; s[11]+=hit; s[12]+=top==9; s[13]+=ce;
                    s[14]+=low==9; s[15]+=(low==9?.09*L*L:0.);
                    s[16]+=L; s[17]+=gap*gap; s[18]+=changed;
                    s[19]+=x[9*size+r]-x[old[r]*size+r]>.1 ? L*L : 0;
                    s[35]=max(s[35],std::abs(L));
                    s[36]+=(z[9][i]-best); s[37]+=(best-z[9][i])>20;
                } else {
                    s[20]+=M*M; s[21]+=hit; s[22]+=ce; s[23]+=low==m;
                    s[24]+=changed;
                }
                if(I){s[25]+=hit; s[26]+=ce; s[27]+=changed;}
                s[28]+=top==m; s[29]+=gap==0;
                s[38]+=changed && top==m; s[39]+=changed && top==9;
                s[40]+=changed && base[r]==9;
                s[41]+=ce>10;
            }
        }
        for(int k=0;k<42;++k) {
            if(k==2 || k==35) continue;
            int den=k>=30&&k<=34?q:
                    (k>=10&&k<=19&&k!=15)||(k==36||k==37)?nh:
                    k>=20&&k<=24?n-nh:
                    k>=25&&k<=27?ni:n;
            if(den) s[k]/=den;
        }
    }
}
