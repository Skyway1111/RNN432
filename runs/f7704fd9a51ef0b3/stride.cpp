// Same batch kernel as the reference, but hold its gradient for two Adam ticks.
#include "../../az/learner.cpp"

extern "C" void paired(Learner *s, int t, int count, int n, const float *x) {
    Batch batch;
    for (int k=0; k<count; ++k) {
        W g={};
        for (int b=0; b<n; b+=16*B) {
            batch.inputs(x+b,n);
            batch.forward(s->w);
            batch.backward(s->w,g);
        }
        for (int i=0; i<P; ++i) ((float*)&g)[i]/=n;
        adam(t+2*k,*s,g);
        adam(t+2*k+1,*s,g);
        x+=N*n;
    }
}
