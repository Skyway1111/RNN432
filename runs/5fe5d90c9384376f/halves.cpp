// Post-main live half-batch control. Preserves the original optimizer steps.
#include "engine.cpp"

extern "C" void halves(int t,int n,const Rate *rate,const double *x,const double *sign,
                       State *state,double *error) {
    Inputs full,half;
    for(int u=0;u<n;u++,t++,x+=2*batch) {
        full.order(x);
        if(t<1536) half.order(x,batch/2);
        for(int k=0;k<8;k++) {
            auto &z=state[k];
            int i=k/2%2,j=k%2;
            Force f={};
            backward(z.w,full,f.g);
            double r=0,q=0;
            if(t<1536) {
                double g[N],halfgrad[N];
                backward(z.w,half,halfgrad);
                double power=0.;
                for(int h=0;h<N;h++) {
                    g[h]=2*halfgrad[h]-f.g[h];
                    power+=g[h]*g[h];
                }
                if(k<4) r=q=std::sqrt(.5*power);
                else { r=std::abs(g[i]); q=M_SQRT2*std::abs(g[8+j]); }
                r*=sign[t*2]; q*=sign[t*2+1];
                if(k>=4) {
                    for(int h:{i,8+j}) {
                        double moved=f.g[h]+(h==i ? r : q*M_SQRT1_2);
                        double left=2*halfgrad[h],right=2*f.g[h]-left;
                        error[0]=std::max(error[0],std::min(std::abs(moved-left),std::abs(moved-right)));
                    }
                }
            }
            double step[N];
            propose(z,rate[t],f,Full,i,j,r,q,step);
            apply(z,step);
        }
    }
}
