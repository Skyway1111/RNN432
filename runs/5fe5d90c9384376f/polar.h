// Rayleigh integration of row gradients (adapted from 51af5099, noise-moments).
#include <algorithm>
#include <cmath>

namespace {
constexpr int N=10, bins=4096;
const double xi[]={-.9602898564975363,-.7966664774136267,-.5255324099163290,-.1834346424956498,
                   .1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
const double wi[]={.1012285362903763,.2223810344533745,.3137066458778873,.3626837833783620,
                   .3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
void field(const double *w,const double *table,double *mean,double *sq) {
    const double a=w[0],b=w[1],d=w[8]-w[6],e=w[9]-w[7];
    for(int t : {-1,1}) {
        const double p=std::max(0.,t*a),q=std::max(0.,t*b);
        const double h=w[2]*p+w[3]*q,l=w[4]*p+w[5]*q;
        double cuts[]={-M_PI_2,t*M_PI_4,a ? std::atan(-h/a) : 0.,b ? std::atan(-l/b) : 0.,M_PI_2};
        std::sort(cuts+1,cuts+4);
        for(int j=0;j<4;j++) {
            if(cuts[j]==cuts[j+1]) continue;
            double c=(cuts[j]+cuts[j+1])/2,tan=std::tan(c);
            const bool active0=h+a*tan>0,active1=l+b*tan>0;
            if(!active0 && !active1) continue;
            const double f=active0 ? d : 0.,g=active1 ? e : 0.,sign=c>t*M_PI_4 ? 1. : -1.;
            const double offset=f*h+g*l, slope=f*a+g*b, norm=std::hypot(offset,slope);
            double panel[18]={cuts[j]};
            int count=1;
            if(norm>8) {
                const double root=std::atan2(-offset,slope);
                for(double z : {root-M_PI,root,root+M_PI}) {
                    if(z>cuts[j+1]+9/norm || z<cuts[j]-9/norm) continue;
                    for(double u : {-9.,-2.,0.,2.,9.}) {
                        const double d0=z+u/norm;
                        if(d0>cuts[j] && d0<cuts[j+1]) panel[count++]=d0;
                    }
                }
            }
            panel[count]=cuts[j+1];
            for(int slab=0;slab<count;slab++) {
              const double center=(panel[slab]+panel[slab+1])/2;
              const double half=(panel[slab+1]-panel[slab])/2;
              for(int k=0;k<8;k++) {
                const double theta=center+half*xi[k],x=std::cos(theta),y=std::sin(theta);
                const double z0=active0 ? h*x+a*y : 0., z1=active1 ? l*x+b*y : 0.;
                const double z=sign*(d*z0+e*z1),index=bins*(1.+z/(1.+std::abs(z)));
                const int bin=std::clamp((int)index,0,2*bins-1);
                const double delta=index-bin,mass=half*wi[k]/(2.*M_PI);
                const double u=sign*mass*((1.-delta)*table[2*bin]+delta*table[2*bin+2]);
                const double v=mass*((1.-delta)*table[2*bin+1]+delta*table[2*bin+3]);
                const double grad[]={f*y+(p>0 ? t*x*(f*w[2]+g*w[4]) : 0.),
                                     g*y+(q>0 ? t*x*(f*w[3]+g*w[5]) : 0.),
                                     f*p*x,f*q*x,g*p*x,g*q*x,-z0,-z1,z0,z1};
                #pragma omp simd
                for(int i=0;i<N;i++) {
                    mean[i]+=u*grad[i];
                    sq[i]+=v*grad[i]*grad[i];
                }
              }
            }
        }
    }
}
}

extern "C" void population(int n,const double *x,const double *table,double *out) {
    for(int i=0;i<n;i++,x+=N,out+=2*N) field(x,table,out,out+N);
}

