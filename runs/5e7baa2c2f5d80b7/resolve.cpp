#include <algorithm>
#include <cmath>
#ifdef REFINE
#include "panels.hpp"
#endif

// E[g], E[g^2] for ONE example, elementwise. Split by s=sign(x), both gates and the label.
extern "C" void field(const double *w, const double *table, double *mean, double *square) {
    constexpr int scale=4096;
    constexpr double g[]={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
    constexpr double h[]={.34785484513745385,.6521451548625461,.6521451548625461,.34785484513745385};
    const double d=w[8]-w[6], e=w[9]-w[7];
    std::fill_n(mean,10,0.);
    std::fill_n(square,10,0.);
    for (int s : {-1,1}) {
        const double a=std::max(0.,s*w[0]), b=std::max(0.,s*w[1]);
        const double c=w[2]*a+w[3]*b, f=w[4]*a+w[5]*b;
        double cuts[]={-M_PI_2,s*M_PI_4,w[0] ? std::atan(-c/w[0]) : 0.,
                       w[1] ? std::atan(-f/w[1]) : 0.,M_PI_2};
        std::sort(cuts+1, cuts+4);
#ifdef REFINE
        double panels[80];
        int n=refine(cuts,panels,w[0],w[1],c,f,d,e,s);
        for(int i=0;i<n;++i) {
            const double mid=.5*(panels[i]+panels[i+1]), width=.5*(panels[i+1]-panels[i]);
#else
        for (int i=0;i<4;++i) {
            const double mid=.5*(cuts[i]+cuts[i+1]), width=.5*(cuts[i+1]-cuts[i]);
#endif
            if (width==0) continue;
            double sign=mid>s*M_PI_4 ? 1. : -1.;
            for (int l=0;l<4;++l) {
                double angle=mid+width*g[l], x=std::cos(angle), y=std::sin(angle);
                double z=std::max(0.,c*x+w[0]*y), t=std::max(0.,f*x+w[1]*y);
                double p=z>0 ? d : 0., q=t>0 ? e : 0.;
                if (z+t==0.) continue;
                double mag=sign*(d*z+e*t);
                double ix=scale*(1.+mag/(1.+std::abs(mag)));
                int k=std::clamp((int)ix,0,2*scale-1);
                double frac=ix-k, mass=width*h[l]/(2.*M_PI);
                double u=sign*mass*((1.-frac)*table[2*k]+frac*table[2*k+2]);
                double v=mass*((1.-frac)*table[2*k+1]+frac*table[2*k+3]);
                double slope[]={p*y+(a>0 ? s*x*(w[2]*p+w[4]*q) : 0.),
                                q*y+(b>0 ? s*x*(w[3]*p+w[5]*q) : 0.),
                                p*a*x,p*b*x,q*a*x,q*b*x,-z,-t};
                for(int j=0;j<8;++j) {
                    mean[j]+=u*slope[j];
                    square[j]+=v*slope[j]*slope[j];
                }
            }
        }
    }
    for (int j=8;j<10;++j) {
        mean[j]=-mean[j-2];
        square[j]=square[j-2];
    }
}

extern "C" void integrate(int n, int noise, const int *times, const double *rates,
                          const double *table, double *state, double *out) {
    for(int i=0;i<n;++i, state+=30) {
        double *w=state, *m=w+10, *v=m+10;
        for(int dt=1;dt<=4096;++dt) {
            double g[10], h[10];
            field(w,table,g,h);
            int t=times[i]+dt;
            const double *lr=rates+3*(t-1);
            for(int j=0;j<10;++j) {
                double second=g[j]*g[j];
                if(noise) second+=(h[j]-second)/1024.;
                m[j]=.9*m[j]+.1*g[j];
                v[j]=.999*v[j]+.001*second;
                w[j]=lr[0]*w[j]-lr[1]*m[j]/(lr[2]*std::sqrt(v[j])+1e-8);
            }
            if(dt==1 || dt==16 || dt==256 || dt==1536 || dt==4096) {
                *out++=w[0]; *out++=w[1];
            }
        }
    }
}
