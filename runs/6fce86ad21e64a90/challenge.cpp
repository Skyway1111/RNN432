#include "paired.cpp"

// Late perturbations use fresh restart coordinates. The surrogate needs no future samples.
extern "C" void challenge(Stock train,int start,int n,int k,const double *x,State *state,int *ev,double *out) {
    int K=2+3*k;
    for(int t=start;t<start+n;++t,x+=2*B) {
        State old[19];
        std::memcpy(old,state,sizeof(old));
        step(train,t,19,x,state);
        auto w=old[0].w;
        double C=std::abs(w[k]*(w[k+8]-w[k+6]));
        double h=curvature(w,x,k).h[K][K];
        double diff=C/(16.*std::sqrt(M_PI))-h;
        // Read-only scalar response. Each row records a block product and the first unstable factor.
        if(t%L==0) {
            out[0]=out[3]=out[4]=1.;
            out[5]=never;
        }
        double eta=rate(t), e=eta/(std::sqrt(state[0].v[K]/(1.-std::pow(.999,t+1)))+1e-8);
        double decay=1.-.001*eta, c=.1*e*h;
        for(int j=0;j<2;++j) {
            out[2+j]=.9*out[2+j]+.1*h*out[j];
            out[j]=decay*out[j]-e*out[2+j];
        }
        out[4]*=.9*decay;
        if(c>=1.9*(1.+decay)) out[5]=std::min(out[5],double(t+1));
        out[6]=std::max(out[6],c);
        if(t%L==L-1) out+=7;
        for(int i=1;i<19;++i) {
            auto e=ev+(i-1)*events;
            if(i>=15 && e[0]==never) {
                double delta=diff*(old[i].w[K]-w[K]);
                adjust(state[i],old[i],K,delta,rate(t),1./std::sqrt(1.-std::pow(.999,t+1)));
            }
            observe(state[0].w,state[i].w,t+1,e);
        }
    }
}
