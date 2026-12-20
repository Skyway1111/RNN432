// Static-mean correction for v. Mode 0 is a bitwise native control, 2 rescales LR.
#include "../../az/learner.cpp"

extern "C" void adjust(Learner *s, int start, int count, int mode, const float *x) {
    constexpr int n = 256;
    Batch batch;
    for (int t=start; t<start+count; ++t) {
        W grad={};
        for(int b=0;b<n;b+=16*B) {
            batch.inputs(x+b,n);
            batch.forward(s->w);
            batch.backward(s->w,grad);
        }
        auto w=(float*)&s->w, m=(float*)&s->m, v=(float*)&s->v;
        double beta=std::pow(.9,t+1);
        double c=(1+beta)/(19*(1-beta));
        float q=c>=.25 ? 0.f : (.25-c)/(1-c);
        float bc=1/(1-beta);
        float lr=.01*std::min(t/16384.,1.)*std::max(std::pow(.01,2.*t/1048576.),.01);
        if (mode==2) lr/=.875f;
        float eta=lr/(1-beta);
        float scale=1./std::sqrt(1.-std::pow(.999,t+1));
        for(int i=0;i<P;++i) {
            float g=((float*)&grad)[i]/n;
            m[i]+=.1f*(g-m[i]);
            if (mode==1) {
                float u=m[i]*bc;
                v[i]=.999f*v[i]+.001f*(q*g*g+(1-q)*u*u);
            } else {
                v[i]=.999f*v[i]+.001f*g*g;
            }
            w[i]=(1-.001f*lr)*w[i]-eta*m[i]/(std::sqrt(v[i])*scale+1.e-8f);
        }
        x+=N*n;
    }
}
