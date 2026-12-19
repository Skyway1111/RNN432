// Exact piecewise CE derivatives at the true cut. Integrate the two common-sign tails analytically.
#include <algorithm>
#include <cmath>

extern "C" void integrate(int n,int k,int l,const double* nodes,const double* intervals,
                          const double* parameters,double* result) {
    constexpr double pi=3.1415926535897932385;
    for (int m=0;m<n;m++,parameters+=4,result+=42) {
        const double a=parameters[0], b=parameters[1], s=a+b;
        const double u=parameters[2], v=parameters[3];
        double split[]={-1-a/v,-1.,-1+a/u,-b/v,0.,b/u};
        std::sort(split,split+6);
        auto add=[&](double weight, const double* f) {
            for(int i=0;i<6;i++) {
                double w=weight*f[i];
                result[i]+=w;
                for(int j=0;j<=i;j++) result[6+6*i+j]+=w*f[j];
            }
        };
        for(int t=0;t<k;t++) {
            const double d=nodes[2*t]/std::min(a,b);
            const double dw=nodes[2*t+1]/std::min(a,b);
            const double h=dw*std::exp(-.25*d*d)/(4*std::sqrt(pi));
            const double z=d/(1.+std::exp(s*d));
            for(int side=0;side<2;side++) {
                double f[]={2*z,2*z,0.,0.,0.,0.};
                f[4+side]=(side ? -1 : 1)*s*z;
                double bound=(side ? -split[0]-.5 : split[5]+.5)*d;
                add(h*std::erfc(bound),f);
            }
            for(int j=1;j<6;j++) {
                double width=(split[j]-split[j-1])*d;
                for(int p=0;p<l;p++) {
                    double x=split[j-1]*d+width*intervals[2*p];
                    double y=x+d;
                    double r=std::abs(x), q=std::abs(y);
                    int i=x<0, h=y<0;
                    bool first=parameters[2+i]*r<b*d, second=parameters[2+h]*q<a*d;
                    double f1=first ? 1./(1.+std::exp(a*d+parameters[2+i]*r)) : z/d;
                    double f2=second ? 1./(1.+std::exp(b*d+parameters[2+h]*q)) : z/d;
                    double f[6]={d*(f1+(second ? 0 : f2)),d*(f2+(first ? 0 : f1))};
                    if(first) f[2+i]+=r*f1;
                    if(second) f[2+h]+=q*f2;
                    f[4+i]-=(first ? a : s)*r*f1;
                    f[4+h]+=(second ? b : s)*q*f2;
                    add(dw*width*intervals[2*p+1]*std::exp(-.5*(x*x+y*y))/(2*pi),f);
                }
            }
        }
        for(int i=0;i<6;i++)
            for(int j=0;j<i;j++) result[6+6*j+i]=result[6+6*i+j];
    }
}
