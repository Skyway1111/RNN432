// Column-major inputs in blocks of lanes, no model-specific approximation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int B=32;
using Batch=double[16][B];
}

extern "C" void iid(int n,const double *a,const double *r,const double *o,const double *x,
                    int tag,int32_t *pred,int32_t *label,int32_t *order) {
    double first[2][16]={};
    for (int j=0;j<16;j++)
        for (int h=0;h<16;h++) first[a[h]>0][j]+=r[16*j+h]*a[h];
    for (int i=0;i<n;i+=B) {
        alignas(64) Batch state[2];
        for (int j=0;j<16;j++) {
            #pragma omp simd
            for (int b=0;b<B;b++) {
                double v=x[i+b];
                double c=v>0?first[1][j]:first[0][j];
                state[1][j][b]=std::max(0.,v*c+a[j]*x[n+i+b]);
            }
        }
        for (int t=2;t<10;t++) {
            auto &old=state[(t-1)%2];
            auto &next=state[t%2];
            for (int j=0;j<16;j++) {
                alignas(64) double z[B]={};
                #pragma GCC unroll 16
                for (int h=0;h<16;h++) {
                    #pragma omp simd
                    for (int b=0;b<B;b++) z[b]+=r[16*j+h]*old[h][b];
                }
                #pragma omp simd
                for (int b=0;b<B;b++) next[j][b]=std::max(0.,z[b]+a[j]*x[t*n+i+b]);
            }
        }
        alignas(64) double best[B]={};
        for (int j=0;j<10;j++) {
            alignas(64) double z[B]={};
            for (int h=0;h<16;h++) {
                #pragma omp simd
                for (int b=0;b<B;b++) z[b]+=o[16*j+h]*state[1][h][b];
            }
            #pragma omp simd
            for (int b=0;b<B;b++) if (j==0 || z[b]>best[b]) {
                best[b]=z[b];
                pred[i+b]=j;
            }
        }
        if (tag<0) continue;
        double m[B],s[B],v[B];
        int p[B],q[B],u[B];
        for (int b=0;b<B;b++) { m[b]=s[b]=v[b]=-INFINITY; p[b]=q[b]=u[b]=-1; }
        for (int t=0;t<10;t++) {
            #pragma omp simd
            for (int b=0;b<B;b++) {
                double c=x[t*n+i+b];
                if (tag && c>v[b]) {
                    v[b]=std::min(c,s[b]);
                    u[b]=c>s[b]?q[b]:t;
                }
                if (c>s[b]) {
                    s[b]=std::min(c,m[b]);
                    q[b]=c>m[b]?p[b]:t;
                }
                if (c>m[b]) {m[b]=c;p[b]=t;}
            }
        }
        for (int b=0;b<B;b++) {
            label[i+b]=q[b];
            if (tag) order[i+b]=100*p[b]+10*q[b]+u[b];
        }
    }
}
