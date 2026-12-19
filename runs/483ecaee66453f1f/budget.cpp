// One-site raw corrections and one-site corrections to the Adam weight proposal.
#include "loop.cpp"

enum { Minimum, Mean, RMS, Maximum, Weight, WeightAndMemory, WeightOwn };

static double size(int mode,double x,double y) {
    if(mode==Minimum) return std::min(std::abs(x),std::abs(y));
    if(mode==Mean) return (std::abs(x)+std::abs(y))/2;
    if(mode==Maximum) return std::max(std::abs(x),std::abs(y));
    return std::sqrt((x*x+y*y)/2);
}

extern "C" void budget(int t,int u,int mode,const double* xy,State* one,State* two,double* log) {
    State* trajectory[]={one,two};
    for(int i=0;i<512;i++,xy+=2*M) {
        Clock clock[]={Clock(t+i),Clock(u+i)};
        Grad f[]={grad(one[i].w,xy),grad(two[i].w,xy)};
        State prior[]={one[i],two[i]};
        State full[]={prior[0],prior[1]}, mask[]={prior[0],prior[1]};
        double correction[2],natural[2],local[2];
        for(int j=0;j<2;j++) {
            update(full[j],clock[j],f[j]);
            trajectory[j][i+1]=full[j];
            if(i>=128)continue;
            auto g=f[j];
            g.g[A]=g.cross;
            update(mask[j],clock[j],g);
            natural[j]=g.cross-f[j].g[A];
            local[j]=mask[j].w[A]-full[j].w[A];
            correction[j]=mode<Weight?natural[j]:local[j];
        }
        if(i>=128)continue;
        double d=size(mode,correction[0],correction[1]);
        for(int j=0;j<2;j++) {
            auto& after=trajectory[j][i+1];
            double plus=std::copysign(d,correction[j]?correction[j]:correction[1-j]);
            double applied=0.;
            if(mode<Weight) {
                auto g=f[j];
                g.g[A]=std::abs(correction[j])==d?g.cross:g.g[A]+plus;
                applied=g.g[A]-f[j].g[A];
                after=prior[j];
                update(after,clock[j],g);
            } else if(mode==WeightOwn) {
                after.w[A]=mask[j].w[A];
            } else {
                if(mode==WeightAndMemory)after=mask[j];
                after.w[A]=full[j].w[A]+plus;
            }
            log[0]=natural[j];
            log[1]=applied;
            log[2]=local[j];
            log[3]=after.w[A]-full[j].w[A];
            log+=4;
        }
    }
}
