#include <chrono>
#include <cstdint>

using Clock = std::chrono::steady_clock;
extern "C" void measure(int,int,const double*,void*,int*,int,int,uint64_t*,uint64_t,int,double*);
extern "C" void replay(int mode, int tile, const double *w, void *x, int *id, int n, int cap,
                       uint64_t *state, uint64_t key, int count, double *out) {
    auto start = Clock::now();
    double result=0., native=0.;
    for(int i=0;i<count;i++) {
        double z[11]{};
        measure(mode,tile,w+432*i,x,id,n,cap,state,key,1,z);
        native+=z[0];
        result+=z[3];
    }
    out[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    out[1]=native;
    out[2]=result;
}
