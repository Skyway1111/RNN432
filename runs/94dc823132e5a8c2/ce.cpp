// Value-only double CE for roots on large calibration batches, 64 examples at once.
#include <cmath>
#include <immintrin.h>
using V=__m512d;
using Tile=V[8];
extern "C" V _ZGVeN8v_exp(V);
extern "C" double ce(const double *w,const double *x,const long long *y,int n) {
    double total=0;
    for(int b=0;b<n;b+=64) {
        Tile states[2][16],z[10];
        for(int t=0;t<10;++t) {
            for(int i=0;i<16;++i) {
                Tile out;
                for(int k=0;k<8;++k)
                    out[k]=_mm512_loadu_pd(x+t*n+b+k*8)*w[i];
                if(t) for(int j=0;j<16;++j) {
                    V weight=_mm512_set1_pd(w[16+16*i+j]);
                    #pragma GCC unroll 8
                    for(int k=0;k<8;++k) out[k]=_mm512_fmadd_pd(weight,states[1-t%2][j][k],out[k]);
                }
                for(int k=0;k<8;++k)
                    states[t%2][i][k]=_mm512_max_pd(out[k],_mm512_setzero_pd());
            }
        }
        for(int i=0;i<10;++i) {
            Tile out={};
            for(int j=0;j<16;++j) {
                V weight=_mm512_set1_pd(w[272+i*16+j]);
                #pragma GCC unroll 8
                for(int k=0;k<8;++k) out[k]=_mm512_fmadd_pd(weight,states[1][j][k],out[k]);
            }
            for(int k=0;k<8;++k) z[i][k]=out[k];
        }
        for(int k=0;k<8;++k) {
            V top=z[0][k],sum={};
            for(int i=1;i<10;++i) top=_mm512_max_pd(top,z[i][k]);
            for(int i=0;i<10;++i) sum+=_ZGVeN8v_exp(z[i][k]-top);
            for(int l=0;l<8;++l)
                total+=std::log(sum[l])+(top[l]-z[y[b+8*k+l]][k][l]);
        }
    }
    return total/n;
}
