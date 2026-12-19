#include "../../az/tiny.cpp"

// Independent batches at exactly the same W. No adaptive state update.
extern "C" void frozen(int n,const double *w,const double *xy,double *out) {
    for(int t=0;t<n;t++) gradient(w,xy+2*batch*t,out+weights*t,true,true);
}
