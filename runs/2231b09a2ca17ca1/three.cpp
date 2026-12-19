// Median of three. Run true fixed-size batches, or take moments of per-row gradients.
#include <algorithm>
#include <cmath>
#include <cstdlib>
constexpr int H=512, K=32;
struct Batch { double x[3][H],label[3][H]; };
struct Grad { double z[K][H]; };

static void prepare(const double *raw,Batch *b) {
    for(int t=0;t<H;t++) {
        for(int half=0;half<2;half++) {
            double x[3]={raw[t+half*H],raw[t+half*H+2*H],raw[t+half*H+4*H]};
            int a=0,m=1,c=2;
            if(x[a]<x[m]) std::swap(a,m);
            if(x[m]<x[c]) std::swap(m,c);
            if(x[a]<x[m]) std::swap(a,m);
            bool near=x[a]-x[m]<=x[m]-x[c];
            int indices[]={m,m,a,c,near ? a:c,near ? c:a};
            for(int l=0;l<(half ? 1:6);l++) {
                if(!half && l==1) continue;
                int j=half ? 1:l, k=indices[j];
                for(int i=0;i<3;i++) {
                    b[j].x[i][t]=x[i==m ? k : i==k ? m : i];
                    b[j].label[i][t]=double(i==k);
                }
            }
        }
    }
}

static void rows(const double *w,const Batch &x,Grad &g) {
    constexpr int N=64;
    for(int p=0;p<H;p+=N) {
        double h[3][4][N],logit[3][N]={},delta[3][4][N]={};
        for(int t=0;t<3;t++) for(int i=0;i<4;i++) {
            for(int k=0;k<N;k++) h[t][i][k]=w[i]*x.x[t][p+k];
            if(t) for(int j=0;j<4;j++) for(int k=0;k<N;k++)
                h[t][i][k]+=w[4+4*i+j]*h[t-1][j][k];
            for(int k=0;k<N;k++) h[t][i][k]=std::max(0.,h[t][i][k]);
        }
        for(int j=0;j<3;j++) for(int i=0;i<4;i++) for(int k=0;k<N;k++)
            logit[j][k]+=w[20+4*j+i]*h[2][i][k];
        #pragma omp simd
        for(int k=0;k<N;k++) {
            double a=logit[0][k],b=logit[1][k],c=logit[2][k];
            double mx=std::max(a,std::max(b,c));
            a=std::exp(a-mx); b=std::exp(b-mx); c=std::exp(c-mx);
            double den=1./(a+b+c);
            logit[0][k]=a*den-x.label[0][p+k];
            logit[1][k]=b*den-x.label[1][p+k];
            logit[2][k]=c*den-x.label[2][p+k];
        }
        for(int j=0;j<3;j++) for(int i=0;i<4;i++) for(int k=0;k<N;k++) {
            double dz=logit[j][k];
            g.z[20+4*j+i][p+k]=dz*h[2][i][k];
            delta[2][i][k]+=w[20+4*j+i]*dz;
        }
        for(int t=2;t>=0;t--) for(int i=0;i<4;i++) {
            for(int k=0;k<N;k++) delta[t][i][k]=h[t][i][k]>0 ? delta[t][i][k]:0.;
            if(t) for(int j=0;j<4;j++) for(int k=0;k<N;k++)
                delta[t-1][j][k]+=w[4+4*i+j]*delta[t][i][k];
        }
        for(int i=0;i<4;i++) for(int k=0;k<N;k++)
            g.z[i][p+k]=delta[0][i][k]*x.x[0][p+k]+delta[1][i][k]*x.x[1][p+k]+delta[2][i][k]*x.x[2][p+k];
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) for(int k=0;k<N;k++)
            g.z[4+4*i+j][p+k]=delta[1][i][k]*h[0][j][k]+delta[2][i][k]*h[1][j][k];
    }
}

extern "C" void median_train(int step,int count,int arms,int mirror,const int *rules,
                             const double *raw,double *state) {
    Batch x[6];
    Grad anchor,mate;
    for(int t=0;t<count;t++,step++,raw+=6*H) {
        prepare(raw,x);
        double lr=.02*std::min(step/16384.,1.)*std::max(.01,std::pow(.01,2.*step/1048576.));
        double r=lr/(1.-std::pow(.9,step+1)), c=1./std::sqrt(1.-std::pow(.999,step+1));
        for(int j=0;j<arms;j++) {
            double *w=state+3*j*K,*m=w+K,*v=m+K;
            int a=rules[2*j], b=rules[2*j+1], q=std::max(a,b);
            if(mirror && (q==2 || q==3)) q=5-q;
            rows(w,x[0],anchor);
            if(q) rows(w,x[q],mate);
            for(int k=0;k<K;k++) {
                double g=0.,h=0.;
                #pragma omp simd reduction(+:g,h)
                for(int p=0;p<H;p++) {
                    g+=anchor.z[k][p];
                    h+=q ? mate.z[k][p] : 0.;
                }
                h=(g+h)/(2*H); g/=H;
                double u=a ? h:g, z=b ? h:g;
                m[k]=.9*m[k]+.1*u;
                v[k]=.999*v[k]+.001*z*z;
                w[k]=(1.-.001*lr)*w[k]-r*m[k]/(c*std::sqrt(v[k])+1.e-8);
            }
        }
    }
}

// All variants receive the same population mean quadrature at their own weights.
// Even endpoints preserve the two exchangeable labels under negation.
extern "C" void moments(int step,int block,int packs,const double *raw,double *state,double *stats) {
    Batch x[6];
    Grad a,b;
    constexpr int J=4;
    double sums[J][4][K]={};
    for(int p=0;p<packs;p++,raw+=6*H) {
        prepare(raw,x);
        for(int j=0;j<J;j++) {
            double *w=state+3*j*K;
            rows(w,x[0],a);
            rows(w,x[2+j%2],b);
            for(int k=0;k<K;k++) {
                double u=0.,v=0.,q=0.,s=0.;
                #pragma omp simd reduction(+:u,v,q,s)
                for(int i=0;i<H;i++) {
                    double g=a.z[k][i],h=g+b.z[k][i];
                    u+=g; v+=g*g; q+=h; s+=h*h;
                }
                sums[j][0][k]+=u;
                sums[j][1][k]+=v;
                sums[j][2][k]+=q;
                sums[j][3][k]+=s;
            }
        }
    }
    double mrate=1.-std::pow(.9,block),vrate=1.-std::pow(.999,block),lr=0.;
    for(int i=step;i<step+block;i++) lr+=.02*(i/16384.)*std::pow(.01,2.*i/1048576.);
    double r=lr/(1.-std::pow(.9,step+block)),c=1./std::sqrt(1.-std::pow(.999,step+block));
    const double n=double(packs*H);
    for(int j=0;j<J;j++) {
        double *w=state+3*j*K,*m=w+K,*v=m+K;
        double tr=0.,base=0.;
        for(int k=0;k<K;k++) {
            double *z=stats+j*3*K;
            double u=sums[j][0][k]/n,q=sums[j][2][k]/n;
            z[k]=u;
            z[K+k]=std::max(0.,sums[j][1][k]/n-u*u);
            z[2*K+k]=std::max(0.,.5*(sums[j][3][k]/n-q*q));
            tr+=z[2*K+k];
            base+=z[K+k];
        }
        for(int k=0;k<K;k++) {
            double *z=stats+j*3*K;
            double g=z[k],var=j<2 ? z[2*K+k]:z[K+k]*tr/std::max(1.e-30,base);
            m[k]+=mrate*(g-m[k]);
            v[k]+=vrate*(g*g+var/1024-v[k]);
            w[k]=(1.-.001*lr)*w[k]-r*m[k]/(c*std::sqrt(v[k])+1.e-8);
        }
    }
}
