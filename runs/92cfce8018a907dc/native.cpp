// FP64 benchmark. Each lane gets one model-independent cached anchor and residual draw.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void residual(int n, const double *w, const double *x,
                         const double *chain, const double *z, const int32_t *y,
                         double *a, double *beta, double *d) {
    constexpr int B=32;
    auto R=reinterpret_cast<const double (*)[16]>(w+16);
    auto O=reinterpret_cast<const double (*)[16]>(w+272);
    for(int b=0;b<n;b+=B) {
        alignas(64) double h[2][16][B]{},score[10][B]{},s[B]{},q[B]{};
        alignas(64) bool mask[10][16][B];
        for(int t=0;t<10;t++) {
            for(int k=0;k<16;k++) {
                alignas(64) double v[B]{};
                if(t) for(int l=0;l<16;l++) {
                    #pragma omp simd
                    for(int i=0;i<B;i++) v[i]+=R[k][l]*h[1-(t&1)][l][i];
                }
                #pragma omp simd
                for(int i=0;i<B;i++) {
                    double p=v[i]+w[k]*x[t*n+b+i];
                    mask[t][k][i]=p>0;
                    h[t&1][k][i]=std::max(0.,p);
                }
            }
        }
        for(int k=0;k<10;k++) for(int l=0;l<16;l++) {
            #pragma omp simd
            for(int i=0;i<B;i++) score[k][i]+=O[k][l]*h[1][l][i];
        }
        for(int i=0;i<B;i++) {
            int j=y[b+i],r=(j==0);
            for(int k=0;k<10;k++) if(k!=j && score[k][i]>score[r][i]) r=k;
            a[b+i]=score[j][i]-score[r][i];
            for(int k=0;k<16;k++) h[1][k][i]=O[j][k]-O[r][k];
        }
        for(int t=9;t>=0;t--) {
            alignas(64) double u[B]{};
            for(int k=0;k<16;k++) {
                #pragma omp simd
                for(int i=0;i<B;i++) {
                    double v=mask[t][k][i]?h[t&1][k][i]:0.;
                    h[t&1][k][i]=v;
                    u[i]+=v*w[k];
                }
            }
            #pragma omp simd
            for(int i=0;i<B;i++) {
                int j=t*n+b+i;
                beta[j]=u[i]*chain[j];
                s[i]+=beta[j]*beta[j];
                q[i]+=beta[j]*z[j];
            }
            if(t) for(int k=0;k<16;k++) {
                alignas(64) double v[B]{};
                for(int l=0;l<16;l++) {
                    #pragma omp simd
                    for(int i=0;i<B;i++) v[i]+=R[l][k]*h[t&1][l][i];
                }
                #pragma omp simd
                for(int i=0;i<B;i++) h[1-(t&1)][k][i]=v[i];
            }
        }
        for(int i=0;i<B;i++) {
            double v=a[b+i];
            d[b+i]=s[i] ? .5*(std::erfc(-(v+q[i])/std::sqrt(.5*s[i]))
                              -std::erfc(-v/std::sqrt(2.5*s[i]))) : 0.;
        }
    }
}
