#include "paired.cpp"

// Hold the forward pass fixed. Replace just the final ReLU derivative on disagreeing examples.
extern "C" int gate_delta(const double *a,const double *w,const double *x,double *g) {
    int count=0;
    double d=w[8]-w[6],e=w[9]-w[7];
    for(int i=0;i<B;++i) {
        double u=x[i],v=x[i+B];
        double p=std::max(0.,a[0]*u),q=std::max(0.,a[1]*u);
        double r=std::max(0.,w[0]*u),s=std::max(0.,w[1]*u);
        bool m=a[0]*v+a[2]*p+a[3]*q>0., n=a[1]*v+a[4]*p+a[5]*q>0.;
        double h=w[0]*v+w[2]*r+w[3]*s,k=w[1]*v+w[4]*r+w[5]*s;
        if(m==(h>0.) && n==(k>0.)) continue;
        ++count;
        double t=u>v ? -1. : 1.;
        double z=t*(d*std::max(0.,h)+e*std::max(0.,k)), f=std::exp(-std::abs(z));
        double dl=t*(z>0. ? 1. : f)/((1.+f)*B);
        double b=(int(m)-int(h>0.))*dl*d,c=(int(n)-int(k>0.))*dl*e;
        g[0]+=b*v+(r>0. ? (b*w[2]+c*w[4])*u : 0.);
        g[1]+=c*v+(s>0. ? (b*w[3]+c*w[5])*u : 0.);
        g[2]+=b*r; g[3]+=b*s; g[4]+=c*r; g[5]+=c*s;
    }
    return count;
}

extern "C" void gates(Stock train,int t,int n,const double *x,State *s,const int *first,int *ev,int *counts) {
    for(int i=0;i<n;++i,++t,x+=2*B) {
        State old[17];
        std::memcpy(old,s,sizeof(old));
        step(train,t,17,x,s);
        for(int j=0;j<16;++j) {
            int group=j/4,*a=ev+j*events;
            int begin=first[j%4];
            if(group && a[2]==never && a[3]==never && t>=begin && (group!=2 || t==begin)) {
                double g[6]={};
                int m=gate_delta(old[0].w,old[j+1].w,x,g);
                if(m) {
                    if(a[4]==never) a[4]=t;
                    counts[j]+=m;
                    double eta=rate(t),bias=1./std::sqrt(1.-std::pow(.999,t+1));
                    for(int h=0;h<6;++h)
                        adjust(s[j+1],old[j+1],h,group==3 ? -g[h] : g[h],eta,bias);
                }
            }
            observe(s[0].w,s[j+1].w,t+1,a);
        }
    }
}
