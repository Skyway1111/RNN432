#include <algorithm>
#include <cmath>

// Canonical order A,C,L,J,D,B,K,E. D,E store contrasts, their m and v belong to row 1.
// Angular splitting and radial moment interpolation adapted from cb52511.
namespace {
constexpr int N=8, bins=4096;
void field(const double *w,const double *table,bool mask,int model,bool sham,double *mean,double *sq) {
    const double A=w[0],C=w[1],L=w[2],J=w[3],D=w[4],B=w[5],K=w[6],E=w[7];
    const double g[]={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
    const double h[]={.34785484513745385,.6521451548625461,.6521451548625461,.34785484513745385};
    for (int s : {-1,1}) {
        const double a=std::max(0.,s*A),b=std::max(0.,s*B);
        const double c=L*a+J*b,f=C*a+K*b;
        double cuts[]={-M_PI_2,s*M_PI_4,A ? std::atan(-c/A) : 0.,B ? std::atan(-f/B) : 0.,M_PI_2};
        std::sort(cuts+1,cuts+4);
        for (int k=0;k<4;++k) {
            const double lo=cuts[k],hi=cuts[k+1];
            if (lo==hi) continue;
            const double t=.5*(lo+hi),x0=std::cos(t),y0=std::sin(t);
            const bool gatej=c*x0+A*y0>0,gatek=f*x0+B*y0>0;
            if (!gatej && !gatek) continue;
            const double d=gatej ? D : 0., e=gatek ? E : 0.;
            const double Z=d*c+e*f,V=d*A+e*B;
            const double R=std::hypot(Z,V);
            double panel[20]={lo};
            int n=0;
            if (R>8) {
                const double root=std::atan2(-Z,V);
                for (double phi : {root-M_PI,root,root+M_PI}) {
                    if (phi<lo-9/R || phi>hi+9/R) continue;
                    for (double delta : {-9.,-2.,0.,2.,9.}) {
                        const double theta=phi+delta/R;
                        if (theta>lo && theta<hi) panel[++n]=theta;
                    }
                }
            }
            panel[++n]=hi;
            const double sign=t>s*M_PI_4 ? 1. : -1.;
            for (int r=0;r<n;++r) {
                const double mid=.5*(panel[r]+panel[r+1]),radius=.5*(panel[r+1]-panel[r]);
                for (int i=0;i<4;++i) {
                    const double theta=mid+radius*g[i],x=std::cos(theta),y=std::sin(theta);
                    const double z=gatej ? c*x+A*y : 0., u=gatek ? f*x+B*y : 0.;
                    const double b0=sign*(d*z+e*u);
                    const double ix=bins*(1.+b0/(1.+std::abs(b0)));
                    const int j=std::clamp((int)ix,0,2*bins-1);
                    const double frac=ix-j, mass=radius*h[i]/(2.*M_PI);
                    const double mu=sign*mass*((1.-frac)*table[2*j]+frac*table[2*j+2]);
                    const double nu=mass*((1.-frac)*table[2*j+1]+frac*table[2*j+3]);
                    const double own=mask ? 0. : d;
                    const double derivative[]={own*y+(a>0 ? s*x*(L*own+C*e) : 0.),
                            e*a*x,(d-(sham ? e : 0.))*a*x,d*b*x,z,e*y+(b>0 ? s*x*(J*d+K*e) : 0.),e*b*x,u};
                    for (int q=0;q<(model==8 ? 8 : 5);++q) {
                        mean[q]+=mu*derivative[q];
                        sq[q]+=nu*derivative[q]*derivative[q];
                    }
                }
            }
        }
    }
}
}

extern "C" void polar(int n,int time,int stop,int site,int model,const double *table,
                      double *w,double *out) {
    double *m=w+N,*v=m+N;
    for (int i=0;i<n;++i,++time) {
        const bool mask=i<stop;
        double g[N]={},sq[N]={};
        field(w,table,mask,model,i<256 && site==2,g,sq);
        if (i<256 && site) {
            const double f=site==1 ? 0. : site==3 ? 4. : site==4 ? .25 : 1.;
            g[1]*=f;
            sq[1]*=f*f;
        }
        const double lr=.04/std::sqrt(2.)*std::min(1.,time/16384.)*std::pow(.01,2.*time/1048576.);
        const double scale=1./std::sqrt(1.-std::pow(.999,time+1));
        for (int q=0;q<N;++q) {
            if (q<(model==8 ? 8 : 5) && !(model==4 && q==3) && !(model==3 && (q==2||q==3))) {
                const double second=g[q]*g[q]+(sq[q]-g[q]*g[q])/1024.;
                m[q]=.9*m[q]+.1*g[q];
                v[q]=.999*v[q]+.001*second;
                w[q]=(1.-.001*lr)*w[q]-(q==4||q==7 ? 2 : 1)*lr*m[q]/(scale*std::sqrt(v[q])+1e-8);
            }
            *out++=w[q];
        }
    }
}
