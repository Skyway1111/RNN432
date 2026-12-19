// Batched four-unit RNN. x has shape [3,B]. Each arm has its own Adam state.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int B=1024, L=128;
using Block = double[L];
using Layer = Block[4];

void gradient(const double *w, const double *x, double *g) {
    const double *R=w+4, *O=w+20;
    std::fill_n(g,32,0.);
    for (int base=0;base<B;base+=L) {
        alignas(64) Layer h[3], back[3];
        alignas(64) Block e[3];
        const auto *a=x+base,*b=a+B,*c=b+B;
        for (int i=0;i<4;i++) {
            #pragma omp simd
            for (int k=0;k<L;k++) h[0][i][k]=std::max(w[i]*a[k],0.);
        }
        for (int t=1;t<=2;t++) for (int i=0;i<4;i++) {
            const double *q=x+t*B+base;
            auto &u=h[t-1];
            #pragma omp simd
            for (int k=0;k<L;k++)
                h[t][i][k]=std::max(0.,q[k]*w[i]+R[4*i]*u[0][k]+R[4*i+1]*u[1][k]
                                       +R[4*i+2]*u[2][k]+R[4*i+3]*u[3][k]);
        }
        for (int j=0;j<3;j++) {
            #pragma omp simd
            for (int k=0;k<L;k++)
                e[j][k]=O[4*j]*h[2][0][k]+O[4*j+1]*h[2][1][k]+
                        O[4*j+2]*h[2][2][k]+O[4*j+3]*h[2][3][k];
        }
        #pragma omp simd
        for (int k=0;k<L;k++) {
            double m=std::max(e[0][k],std::max(e[1][k],e[2][k]));
            double p=std::exp(e[0][k]-m),q=std::exp(e[1][k]-m),r=std::exp(e[2][k]-m);
            double f=1/(p+q+r);
            bool y0=(b[k]<a[k])!=(c[k]<a[k]), y1=(a[k]<=b[k])!=(c[k]<b[k]);
            e[0][k]=p*f-y0; e[1][k]=q*f-y1; e[2][k]=r*f-(!y0 && !y1);
        }
        for (int i=0;i<4;i++) {
            #pragma omp simd
            for (int k=0;k<L;k++)
                back[2][i][k]=h[2][i][k]>0 ? O[i]*e[0][k]+O[4+i]*e[1][k]+O[8+i]*e[2][k] : 0.;
        }
        for (int t=1;t>=0;t--) for (int i=0;i<4;i++) {
            auto &u=back[t+1];
            #pragma omp simd
            for (int k=0;k<L;k++)
                back[t][i][k]=h[t][i][k]>0 ? R[i]*u[0][k]+R[4+i]*u[1][k]+
                                                R[8+i]*u[2][k]+R[12+i]*u[3][k] : 0.;
        }
        for (int i=0;i<4;i++) {
            double z=0.;
            #pragma omp simd reduction(+:z)
            for (int k=0;k<L;k++)
                z+=back[0][i][k]*a[k]+back[1][i][k]*b[k]+back[2][i][k]*c[k];
            g[i]+=z;
            for (int j=0;j<4;j++) {
                z=0.;
                #pragma omp simd reduction(+:z)
                for (int k=0;k<L;k++)
                    z+=back[1][i][k]*h[0][j][k]+back[2][i][k]*h[1][j][k];
                g[4+4*i+j]+=z;
            }
            for (int j=0;j<3;j++) {
                z=0.;
                #pragma omp simd reduction(+:z)
                for (int k=0;k<L;k++) z+=e[j][k]*h[2][i][k];
                g[20+4*j+i]+=z;
            }
        }
    }
    for(int i=0;i<32;i++) g[i]/=B;
}
}

extern "C" void evolve(int arms,int steps,int pools,double *state,
                       const double *x,const signed char *route,const double *rates) {
    for(int t=0;t<steps;t++,x+=pools*3*B) {
        auto [eta,im,iv] = std::array<double,3>{rates[3*t],rates[3*t+1],rates[3*t+2]};
        for(int arm=0;arm<arms;arm++) {
            double *w=state+arm*96,*m=w+32,*v=m+32, g[32], a[32];
            auto *s=route+(arm*steps+t)*32;
            gradient(w,x,g);
            if (pools==2) {
                gradient(w,x+3*B,a);
                for(int j=0;j<32;j++) switch(s[j]) {
                    case -1: g[j]=a[j]; break;
                    case 2: g[j]=std::max(g[j],a[j]); break;
                    case -2: g[j]=std::min(g[j],a[j]); break;
                    case 3: g[j]=.5*(g[j]+a[j]); break;
                }
            }
            for (int i=0;i<32;i++) {
                m[i]=.9*m[i]+.1*g[i];
                v[i]=.999*v[i]+.001*g[i]*g[i];
                w[i]=(1-.001*eta)*w[i]-(eta*im)*m[i]/(std::sqrt(v[i]*iv)+1.e-8);
            }
        }
    }
}

extern "C" void batches(int n,const double *w,const double *x,double *out) {
    for(int j=0;j<n;j++) gradient(w,x+j*3*B,out+32*j);
}
