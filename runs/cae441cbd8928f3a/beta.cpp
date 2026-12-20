// Reciprocal changes to the decay time of Adam's squared-gradient state.
#include "sweep.cpp"

extern "C" void exchange(int len,int H,int B,int n,int span,double target,
        const double* data,const State* start,const int* orders,double* out) {
    const int commit=6*len;
    Tour T{6,len,H,B,1,0,span,target,data,{},{}};
    T.init(start->w);
    for(int arm=0;arm<5;arm++) for(int j=0;j<n;++j) {
        State S=*start;
        Summary Q{H+1,H+1};
        Q.check(S.w,0,1,span,target);
        for(int t=0;t<H;++t) {
            int ix=t<commit ? orders[j*6+t/len]*len + t%len : t;
            auto g=grad(S.w,data+2*B*ix,B);
            const auto& u=T.step[t];
            bool fast=arm==1 || (arm==2 && t<commit) || (arm==3 && t>=commit);
            double scale=fast ? u.fastDen : u.den;
            if ((arm==2 || arm==3) && t>=commit) {
                double prod=std::pow(fast?.999:.9,commit)*std::pow(fast?.9:.999,t+1-commit);
                scale=1/std::sqrt(1-prod);
            }
            for(int i=0;i<10;i++) {
                S.m[i]=.9*S.m[i]+.1*g[i];
                S.v[i]=fast ? .9*S.v[i]+.1*g[i]*g[i] : .999*S.v[i]+.001*g[i]*g[i];
                double num=arm==4 ? u.rate*(1.-std::pow(.9,t+1))*g[i] : u.rate*S.m[i];
                S.w[i]=u.shrink*S.w[i]-num/(scale*std::sqrt(S.v[i])+1e-8);
            }
            Q.check(S.w,t+1,1,span,target);
        }
        Q.save(out+12*(arm*n+j));
    }
}
