// Uncollapsed rerating. Standard array loops, independent of the timing and sparse kernels.
#include <algorithm>
#include <cstdint>
#include <cmath>

extern "C" void repeat(int n,const double *w,const double *x,int32_t *hit) {
    constexpr int B=32;
    for (int i=0;i<n;i+=B) {
        alignas(64) double h[2][16][B]{};
        for (int t=0;t<10;++t) {
            auto &prev=h[(t+1)&1];
            auto &next=h[t&1];
            for (int j=0;j<16;++j) {
                alignas(64) double v[B]{};
                if (t) {
                    #pragma GCC unroll 16
                    for (int k=0;k<16;++k)
                        for (int b=0;b<B;++b)
                            v[b]+=w[16+16*j+k]*prev[k][b];
                }
                for (int b=0;b<B;++b) next[j][b]=std::max(0.,v[b]+w[j]*x[n*t+i+b]);
            }
        }
        alignas(64) double best[B]{}, top[B],runner[B];
        int pred[B]{},winner[B]{},label[B]{};
        for (int b=0;b<B;++b) top[b]=runner[b]=-INFINITY;
        for(int j=0;j<10;++j) {
            alignas(64) double v[B]{};
            for (int k=0;k<16;++k)
                for (int b=0;b<B;++b)
                    v[b]+=w[272+16*j+k]*h[1][k][b];
            for (int b=0;b<B;++b) {
                if (j==0 || best[b]<v[b]) {
                    best[b]=v[b];
                    pred[b]=j;
                }
                double z=x[j*n+i+b];
                if(z>runner[b]) {
                    runner[b]=std::min(z,top[b]);
                    label[b]=z>top[b] ? winner[b] : j;
                }
                if(z>top[b]) {top[b]=z;winner[b]=j;}
            }
        }
        for (int b=0;b<B;++b) hit[i+b]=label[b]==pred[b];
    }
}
