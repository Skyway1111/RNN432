// Paired sampling, true binary CE and the original FP64 ARC update.
#include "../../az/tiny.cpp"

struct Case { double w[10],m[10],v[10]; };
struct Sources { int first, second, scale; };

extern "C" void pairs(int age, int count, int arms, const double *data, Case *states,
                      const Sources *policies, double *out) {
    for (int t=0;t<count;++t,++age,data+=2048) {
        const double rate = .04/std::sqrt(2.)*std::min(age/16384.,1.)*
                            std::max(std::pow(.01,2.*age/1048576.),.01);
        const double lr = rate/(1.-std::pow(.9,age+1)), c2 = 1./std::sqrt(1.-std::pow(.999,age+1));
        // 0 iid. 1 duplicated. 2 all exchanged. 3/4 exchange on one side only.
        alignas(64) double x[4][2048];
        const double *inputs[] = {data,x[0],x[1],x[2],x[3]};
        for (int k=0;k<512;k++) {
            double a=data[k],b=data[k+1024];
            for(int j=0;j<4;j++) {
                bool swap = j==1 || (j==2 && a+b>0.) || (j==3 && a+b<=0.);
                x[j][k]=a;
                x[j][k+1024]=b;
                x[j][k+512]=swap ? b : a;
                x[j][k+1536]=swap ? a : b;
            }
        }
        for(int j=0;j<arms;j++) {
            auto &s=states[j];
            const int a=policies[j].first, b=policies[j].second;
            double mult=.5*policies[j].scale, gm[10],gv[10];
            gradient(s.w,inputs[a],gm,true,true);
            if (a!=b) gradient(s.w,inputs[b],gv,true,true);
            for(int k=0;k<10;k++){
                double q=a==b ? gm[k] : gv[k];
                s.m[k]=.9*s.m[k]+.1*gm[k];
                s.v[k]=.999*s.v[k]+.001*q*q;
                *out++=s.w[k]=(1.-.001*(mult*rate))*s.w[k]-(mult*lr)*s.m[k]/(c2*std::sqrt(s.v[k])+1.e-8);
            }
        }
    }
}
