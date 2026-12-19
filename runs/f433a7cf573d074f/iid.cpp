// Reference classifier. Each SIMD lane is one independent Gaussian input sequence.
#include <algorithm>
#include <cstdint>
#include <cstring>

extern "C" void classify(int n, const double *a, const double *R, const double *O,
                         const double *inputs, int32_t *labels, int32_t *second, int32_t *tags) {
    constexpr int B=16;
    #pragma omp parallel for schedule(static)
    for (int i=0;i<n;i+=B) {
        alignas(64) double h[16][B], u[16][B], x[B];
        double m[B], s[B], third[B];
        int top[B], q[B], r[B];
        for (int b=0;b<B;b++) {
            m[b]=s[b]=third[b]=-1.e300;
            top[b]=q[b]=r[b]=-1;
        }
        for (int t=0;t<10;t++) {
            for (int b=0;b<B;b++) {
                const double v=inputs[10*(i+b)+t];
                x[b]=v;
                if (v>m[b]) {
                    third[b]=s[b]; r[b]=q[b];
                    s[b]=m[b]; q[b]=top[b];
                    m[b]=v; top[b]=t;
                } else if (v>s[b]) {
                    third[b]=s[b]; r[b]=q[b];
                    s[b]=v; q[b]=t;
                } else if (v>third[b]) {
                    third[b]=v; r[b]=t;
                }
            }
            for (int j=0;j<16;j++) {
                alignas(64) double z[B]={};
                if (t) for (int k=0;k<16;k++) {
                    #pragma omp simd
                    for (int b=0;b<B;b++) z[b]+=R[16*j+k]*h[k][b];
                }
                #pragma omp simd
                for (int b=0;b<B;b++) u[j][b]=std::max(0.,z[b]+a[j]*x[b]);
            }
            std::memcpy(h,u,sizeof(h));
        }
        for (int b=0;b<B;b++) {
            int last=std::max({top[b],q[b],r[b]});
            int g=last==r[b]?0:last==q[b]?1:2;
            tags[i+b]=6*q[b]+3*(last==9)+g;
        }
        for (int j=0;j<10;j++) {
            alignas(64) double z[B]={};
            for (int k=0;k<16;k++) {
                #pragma omp simd
                for (int b=0;b<B;b++) z[b]+=O[16*j+k]*h[k][b];
            }
            for (int b=0;b<B;b++) if (!j || z[b]>m[b]) {m[b]=z[b];top[b]=j;}
        }
        for (int b=0;b<B;b++) {labels[i+b]=top[b];second[i+b]=q[b];}
    }
}
