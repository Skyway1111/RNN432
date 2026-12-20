// Frozen gradient for two ticks, or correct only Adam's v input.
#include "../../az/learner.cpp"

static void step(int t, int n, bool correct, Learner &s, const W &gradient) {
    auto w=(float*)&s.w, m=(float*)&s.m, v=(float*)&s.v;
    auto g=(const float*)&gradient;
    double b=std::pow(.9,t+1), c=(1+b)/(19*(1-b)), r=n/1024.;
    float q=c>=r ? 0.f : (r-c)/(1-c);
    float bc=1/(1-b);
    float lr=.01*std::min(t/16384.,1.)*std::max(std::pow(.01,2.*t/1048576.),.01);
    float eta=lr/(1-b);
    float scale=1./std::sqrt(1.-std::pow(.999,t+1));
    for(int i=0;i<P;++i) {
        m[i]+=.1f*(g[i]-m[i]);
        float u=m[i]*bc;
        v[i]=correct ? std::fma(.001f,q*g[i]*g[i]+(1-q)*u*u,.999f*v[i])
                     : std::fma(.001f*g[i],g[i],.999f*v[i]);
        w[i]=(1-.001f*lr)*w[i]-eta*m[i]/(std::sqrt(v[i])*scale+1.e-8f);
    }
}

extern "C" void variant(Learner *s,int t,int count,int n,const float *x, int mode) {
    Batch batch;
    for(int k=0;k<count;++k) {
        W g={};
        for(int b=0;b<n;b+=16*B) {
            batch.inputs(x+b,n);
            batch.forward(s->w);
            batch.backward(s->w,g);
        }
        for(int i=0;i<P;++i) ((float*)&g)[i]/=n;
        step(t++,n,mode==1,*s,g);
        if(mode==2) step(t++,n,false,*s,g);
        x+=N*n;
    }
}
