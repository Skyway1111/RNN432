#include "suffix.hpp"
// Materialize just the addressed strip. Its coefficients depend on h8 only.
extern "C" void suffix(int n,int det,const Net& w,const double* d,const double* x,
                       const double* z,int* y,int* dropped) {
    for(int row=0;row<n;row++,d+=D,x++,z++,y+=11,dropped+=11) {
        Knots k(w,d);
        Sorted order(k);
        Rule exact;
        exact.n=1;
        exact.side[0]={INF,0,ALL};
        Rule rr[]={split(k,best_cut(k)),pack(k,order,6),exact,
                   split(k,det),single(w,d,3),single(w,d,5),pack(k,order,2)};
        int out=0;
        for(int i=0;i<7;i++) {
            auto& r=rr[i];
            Strip strip(r,k,*x);
            double b[D],m[D],u[D];
            project(w,strip.on,d,b,m);
            eval(b,m,*x,u);
            Knots last(w,u);
            bool bad9=risk(k,r,*x).flag;
            auto append=[&](const Rule& rule) {
                y[out]=forecast(w,u,rule,*z);
                dropped[out++]=bad9 || risk(last,rule,*z).flag;
            };
            if(i!=2) append(split(last,best_cut(last)));
            if(i<3) {
                int cut;
                Rule a=fixed(w,b,m,strip.lo,strip.hi,cut);
                if(i==0) append(a);
                a.side[0].hi=last.t[cut];
                append(a);
                if(i==0) {
                    auto zero=single(w,d,0);
                    project(w,zero.side[0].on,d,b,m);
                    Rule static_rule=fixed(w,b,m,-INF,INF,cut);
                    static_rule.side[0].hi=last.t[cut];
                    append(static_rule);
                }
            }
        }
        assert(out==11);
    }
}
