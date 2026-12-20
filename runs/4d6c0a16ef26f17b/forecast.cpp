#include "rules.hpp"
constexpr int NR=16, NS=4;
extern "C" void panel(int n,int detector,const Net& w,const double* d,const double* old,
                      const double* x,int* y,double* summary) {
    for(int row=0;row<n;row++,d+=D,old+=D,x++,y+=NR) {
        Knots k(w,d), prior(w,old);
        int cut=best_cut(k), saved=best_cut(prior);
        Sorted order(k);
        Rule rr[NR]={
            split(k,cut),split(k,detector),split(k,detector,true),
            single(w,d,0),single(w,d,2),single(w,d,3),single(w,d,5),
            single(w,d,7),single(w,d,9),
            pack(k,order,1),pack(k,order,2),pack(k,order,3),pack(k,order,6),
            trio(k,detector),split(prior,saved),split(k,saved)
        };
        for(int j=0;j<NR;j++) {
            y[j]=forecast(w,d,rr[j],*x);
            Risk a=risk(k,rr[j],*x);
            double* s=summary+j*NS;
            s[0]+=a.count;
            s[1]+=a.any;
            s[2]+=a.any*(1.-a.any);
            s[3]+=a.flag;
        }
        summary[NR*NS]+=(cut!=saved);
        summary[NR*NS+1]+=(cut!=detector);
        int m=0;
        for(double q:k.q) m+=(q>.001 && q<.999);
        summary[NR*NS+2]+=m;
    }
}
