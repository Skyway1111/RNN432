// Map a learned layer-specific variance fraction to the existing correction.
#include "variants.cpp"

extern "C" void calibrated(Learner *s,int count,const int *n,const float *x) {
    Batch batch;
    constexpr int cut[]={0,16,272,432};
    for(int t=0;t<count;++t,x+=N*128,n+=3) {
        W g={};
        batch.inputs(x,128);
        batch.forward(s->w);
        batch.backward(s->w,g);
        for(int i=0;i<P;++i) ((float*)&g)[i]/=128;
        Learner old=*s;
        for(int b=0;b<3;++b) {
            Learner z=old;
            step(t,n[b],true,z,g);
            for(int j=0;j<3;++j)
                std::copy((float*)&z+j*P+cut[b],(float*)&z+j*P+cut[b+1],(float*)s+j*P+cut[b]);
        }
    }
}
