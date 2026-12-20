// Rebuild the actual direct and ordered kernels from arc-cost. Identical Box-Muller and 512-row tiles.
#include "bank.h"
#include "sorted.h"
#include <vector>
extern "C" long iid(int mode, int tile, const double *w, float *x, int n, uint64_t *state, int *result) {
    if (mode==6) return ordered(w,x,n,tile,nullptr,result);
    auto t=Clock::now();
    alignas(64) float f[432];
    for (int i=0;i<432;i++) f[i]=w[i];
    *result=tile==4 ? baseline<4>(mode,f,x,n,state) : baseline<8>(mode,f,x,n,state);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
extern "C" void points(const double*,int,const double*,const int*,const double*,long,int,double*);
extern "C" void sweep(int,double,const double*,const double*,const double*,const double*,
                      const int*,long,double*,int);
struct Query {
    const double *x,*weights,*tilt,*trial;
    const int *spec;
    int n,setup,cap;
};
extern "C" long original64(const double *w, const Query *q, int count, double *z) {
    auto t=Clock::now();
    for (int b=0;b<count;b++,q++,z+=4) {
        int stride=q->trial ? 2 : 8;
        std::vector<double> y(stride*q->n);
        int cap=q->cap-q->setup;
        if (q->trial) points(w,q->n,q->x,q->spec,q->trial,cap,0,y.data());
        else {
            double r[256],o[160];
            for (int i=0;i<16;i++) {
                for (int j=0;j<16;j++) r[16*i+j]=w[16+16*j+i];
                for (int j=0;j<10;j++) o[10*i+j]=w[272+16*j+i];
            }
            sweep(q->n,5.5,w,r,o,q->x,q->spec,cap,y.data(),0);
        }
        int n=0,price=q->setup;
        double mass=0,err=0;
        for (;n<q->n;n++) {
            auto p=y.data()+stride*n;
            int paid=p[q->trial ? 1:3];
            if (!paid) break;
            price+=paid;
            mass+=q->weights[n];
            err+=q->weights[n]*q->tilt[n]*(1.-(q->trial ? p[0] : p[0]+p[1]+p[2]));
        }
        z[0]=1.-err/mass;
        z[1]=n<q->n ? q->cap:price;
        z[2]=n;
        z[3]=price;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
