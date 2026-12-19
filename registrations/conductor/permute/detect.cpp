#include <algorithm>
#include <cmath>
// Evaluate all sites on the same history. Accuracy is scored independently.
extern "C" void detect(int m,int n,const double *w,const double *x,double *loss){
    constexpr int B=32;
    for(int j=0;j<m;j++,w+=432,loss+=16) {
        alignas(64) double ss[16][B]={};
        for(int off=0;off<n;off+=B){
            alignas(64) double a[2][16][B]={},mx[B]={};
            for(int t=0;t<10;t++){
                alignas(64) double inc[B];
                auto p=x+t*n+off;
                for(int i=0;i<B;i++){inc[i]=std::max(0.,p[i]-mx[i]);mx[i]+=inc[i];}
                auto h=a[1-(t&1)],u=a[t&1];
                for(int k=0;k<16;k++){
                    alignas(64) double r[B]={};
                    if(t)for(int l=0;l<16;l++) {
                        #pragma omp simd
                        for(int i=0;i<B;i++)r[i]+=w[16+16*k+l]*h[l][i];
                    }
                    #pragma omp simd
                    for(int i=0;i<B;i++)u[k][i]=std::max(0.,r[i]+w[k]*p[i]);
                    if(w[k]>0) {
                        double s=1./w[k];
                        #pragma omp simd
                        for(int i=0;i<B;i++){
                            double d=s*u[k][i]-inc[i];
                            ss[k][i]+=d*d;
                        }
                    }
                }
            }
        }
        for(int k=0;k<16;k++){
            double v=0;
            for(int i=0;i<B;i++)v+=ss[k][i];
            loss[k]=w[k]>0?v/(10*n):INFINITY;
        }
    }
}
