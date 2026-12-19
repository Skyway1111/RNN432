#include <algorithm>
#include <cstdint>

// Time-major input. Each SIMD lane evaluates an independent sequence.
extern "C" void choices(int models, int n, const double* w, const double* x, int32_t* out, int32_t* second) {
    constexpr int B=32;
    for (int i=0; i<n; i++) {
        int first=0, next=1;
        if (x[i+n]>x[i]) std::swap(first,next);
        for (int t=2; t<10; t++) {
            if (x[i+t*n]>x[i+first*n]) {
                next=first;
                first=t;
            } else if (x[i+t*n]>x[i+next*n]) next=t;
        }
        second[i]=next;
    }
    for (int j=0; j<models; j++, w+=432, out+=n) {
        for (int row=0; row<n; row+=B) {
            alignas(64) double H[2][16][B], score[B]={};
            for (int k=0; k<16; k++)
                for (int i=0; i<B; i++)
                    H[0][k][i]=std::max(0.,x[row+i]*w[k]);
            for (int t=1; t<10; t++) {
                const double (*h)[B]=H[1-(t&1)];
                double (*u)[B]=H[t&1];
                for (int k=0; k<16; k++) {
                    alignas(64) double v[B]={};
                    for (int l=0; l<16; l++) {
                        #pragma omp simd
                        for (int i=0; i<B; i++) v[i]+=h[l][i]*w[16+16*k+l];
                    }
                    #pragma omp simd
                    for (int i=0; i<B; i++) u[k][i]=std::max(0.,v[i]+x[n*t+row+i]*w[k]);
                }
            }
            for (int k=0; k<10; k++) {
                alignas(64) double v[B]={};
                for (int l=0; l<16; l++) {
                    #pragma omp simd
                    for (int i=0; i<B; i++) v[i]+=H[1][l][i]*w[272+16*k+l];
                }
                for (int i=0; i<B; i++) if (k==0 || v[i]>score[i]) {out[row+i]=k; score[i]=v[i];}
            }
        }
    }
}
