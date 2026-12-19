// CPU binary64. Only the recurrent self-edge of unit k contributes here.
#pragma once
#include <algorithm>
#include <cmath>

struct Moments { double mean, second; };

inline Moments population(const double *w, int k, const double *table) {
    // (x,y)=p*r*(cos θ,sin θ). Integrate θ analytically split by gates and label.
    constexpr double node[]={.1834346424956498,.525532409916329,.7966664774136267,.9602898564975363};
    constexpr double weight[]={.362683783378362,.3137066458778873,.2223810344533745,.1012285362903763};
    constexpr int size=32768;
    int j=1-k;
    double p=w[k]<0 ? -1. : 1.;
    double B=p*w[k], A=p*w[j], H=std::max(0.,A);
    double D=w[8+j]-w[6+j], E=w[8+k]-w[6+k], C=B*E;
    if(C==0.) return {};
    double v=w[2+3*k]*B+w[3+k]*H, u=w[3+j]*B+w[2+3*j]*H;
    double lo=std::atan2(-v,B);
    double cuts[]={lo,std::max(lo,M_PI_4),A!=0. ? std::max(lo,std::atan(-u/A)) : lo,M_PI_2};
    if(cuts[1]>cuts[2]) std::swap(cuts[1],cuts[2]);
    Moments out{};
    for(int i=0;i<3;i++) {
        double l=cuts[i], h=cuts[i+1];
        if(h<=l) continue;
        double mid=.5*(l+h), t=mid>M_PI_4 ? p : -p;
        double d=u*std::cos(mid)+A*std::sin(mid)>0. ? D : 0.;
        double a=t*(d*u+E*v), b=t*(d*A+C);
        double norm=std::hypot(a,b);
        double panels[40]={l};
        int n=1;
        if(norm>2.) {
            double root=std::atan2(-a,b);
            if(root>M_PI_2) root-=M_PI;
            if(root<-M_PI_2) root+=M_PI;
            for(double z : {root-M_PI,root,root+M_PI}) {
                if(z<l-M_PI_2 || z>h+M_PI_2) continue;
                for(double r : {-4096.,-1024.,-256.,-64.,-16.,-4.,-1.,0.,1.,4.,16.,64.,256.,1024.,4096.}) {
                    double angle=z+r/norm;
                    if(std::abs(r)<M_PI_2*norm && l<angle && angle<h) panels[n++]=angle;
                }
            }
        }
        panels[n]=h;
        for(int r=0;r<n;r++) {
            double q=.5*(panels[r]+panels[r+1]), width=.5*(panels[r+1]-panels[r]);
            for(int l=0;l<4;l++) for(double sign : {-1.,1.}) {
                double angle=q+sign*width*node[l], x=std::cos(angle);
                double value=x*a+std::sin(angle)*b;
                double id=size*(1.+value/(1.+std::abs(value)));
                int ix=std::clamp(int(id),0,2*size-1);
                const double *f=table+2*ix;
                double z=id-ix, mass=width*weight[l]/(2*M_PI);
                out.mean+=mass*t*C*x*(f[0]+z*(f[2]-f[0]));
                out.second+=mass*C*C*x*x*(f[1]+z*(f[3]-f[1]));
            }
        }
    }
    return out;
}
