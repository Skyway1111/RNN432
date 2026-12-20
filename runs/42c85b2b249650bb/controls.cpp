// Auxiliary controls on the first 1024 ticks only.
#include "variants.cpp"

extern "C" void early(Learner *s,int count,const float *x,int mode,float *audit) {
    Batch batch;
    W v={};
    for(int t=0;t<count;++t,x+=N*128) {
        W g={};
        batch.inputs(x,128);
        batch.forward(s->w);
        batch.backward(s->w,g);
        for(int i=0;i<P;++i) ((float*)&g)[i]/=128;
        if(mode==0) { step(t,128,false,*s,g); continue; }
        W old=s->w;
        Learner comparison={old,s->m,mode==2 ? v : s->v};
        step(t,mode==1 ? 512 : 128,true,comparison,g);
        if(mode!=2) { *s=comparison; continue; }
        v=comparison.v;
        step(t,128,false,*s,g);
        auto z=(float*)&old,w=(float*)&s->w,u=(float*)&comparison.w;
        double a=0,b=0;
        for(int i=0;i<P;++i) {
            a+=std::pow(double(w[i])-z[i],2);
            b+=std::pow(double(u[i])-z[i],2);
        }
        if(!a || !b) continue;
        double c=std::sqrt(b/a), e=0;
        for(int i=0;i<P;++i) {
            w[i]=z[i]+c*(double(w[i])-z[i]);
            e+=std::pow(double(w[i])-z[i],2);
        }
        audit[2*t]=c;
        audit[2*t+1]=std::abs(std::sqrt(e/b)-1);
    }
}
