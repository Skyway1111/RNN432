// Two fluctuating decisions driven by a compound Poisson law of tie margins.
// Shared slow weights are forecasts from the D arm. There is no network or ReLU evaluation here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
constexpr int n=8;
constexpr double pi=3.141592653589793;
struct Block {
    double count,x[n],F[n],v[n],J[2][n];
};
struct State {
    double nu[2],p[2],slope,v[n];
};
struct Sum {
    double q[2]{},slope=0;
    void add(int s,double a,double b){
        q[s]+=a;
        slope+=b;
    }
};

double factor(int j,double v,double bias){
    return (j>=2&&j<=3?2.:1.)/(std::sqrt(v/bias)+1.e-8);
}
State start(const double *init,const Block &q) {
    State z{};
    double G=0,H=0,K=0,A=0,B=0;
    for(int i=0;i<n;i++){
        z.v[i]=init[2+n+i];
        double d=factor(i,z.v[i],1.-std::pow(.999,8192));
        double a=q.J[0][i],b=q.J[1][i];
        G+=a*a*d; H+=a*b*d; K+=b*b*d;
        A+=a*d*(init[2+i]-q.F[i]); B+=b*d*(init[2+i]-q.F[i]);
    }
    z.p[0]=(K*A-H*B)/(G*K-H*H);
    z.p[1]=(G*B-H*A)/(G*K-H*H);
    z.nu[0]=init[0]; z.nu[1]=init[1];
    return z;
}

void update(State &z,const Block &q,const double *ds,const Sum &m,const Sum &v,double beta,
            double eta,double bias,double tau,int B,bool dynamic) {
    for(int i=0;i<2;i++)
        z.p[i]=beta*z.p[i]+(1.-beta)*(m.q[i]/B-(1-2*i)*tau/4);
    z.slope=beta*z.slope+(1.-beta)*(m.slope/B-tau);
    double a=0,b=0;
    for(int i=0;i<n;i++){
        double j=q.J[0][i],k=q.J[1][i];
        if(dynamic){
            double g=q.F[i]+ds[i]*(v.slope/1024-tau)+j*(v.q[0]/1024-tau/4)+k*(v.q[1]/1024+tau/4);
            z.v[i]+=.001*(g*g-z.v[i]);
        }
        double d=factor(i,dynamic?z.v[i]:q.v[i],bias);
        double step=d*(q.F[i]+j*z.p[0]+k*z.p[1]+ds[i]*z.slope)+.001*q.x[i];
        a+=j*step; b+=k*step;
    }
    z.nu[0]-=eta*a; z.nu[1]-=eta*b;
}

void record(double *out,const State &z,double S){
    for(int i=0;i<2;i++) {
        double a=z.nu[i]/S,t=std::abs(a);
        out[0]+=std::abs(std::atan((1.-2*i)+a)-(1.-2*i)*pi/4)/(2*pi);
        out[1+i]+=a;
        out[3+i]+=a*a;
        out[5]+=t>.001;
        out[6]+=t>.001?t:0.;
        out[7]+=t;
        out[8]+=t*t*t*t;
        out[9]+=t*S>.25;
        out[10]+=t*S>.25?t:0.;
    }
}
}

extern "C" void simulate(int reps,uint64_t seed,int blocks,const Block *path,const double *init,
                         double beta,int B,int controls,int kind,double window,double *out) {
    double edit[]={-1.,1.,-2.,-.5,-1.};
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> gauss(0.,std::sqrt(.5));
    auto uniform=[&]{return std::generate_canonical<double,53>(engine);};
    for(int run=0;run<reps;run++){
        double elapsed=0;
        State z[3];
        for(int j=0;j<controls;j++) z[j]=start(init,*path);
        for(int k=0;k<blocks;k++){
            const auto &q=path[k];
            double S=q.x[0]*q.x[2]+q.x[1]*q.x[3];
            double ds[n]={q.x[2],q.x[3],q.x[0],q.x[1]};
            double tau=-pi*pi/(12*std::sqrt(pi)*S*S)*(1.-7*pi*pi/(40*S*S));
            double kappa=1./(8*std::sqrt(pi)*S);
            double intensity=window/(std::sqrt(pi)*S);
            std::poisson_distribution<int> shared(B*intensity),extra(std::max(1.,(1024-B)*intensity));
            for(int step=0;step<q.count;step++,elapsed++){
                double t=8192+elapsed,eta=.04/std::sqrt(2.)*t/16384.*std::pow(.01,t/524288.);
                double bias=1.-std::pow(.999,t+1.);
                int size=shared(engine),total=size+(B<1024?extra(engine):0);
                Sum pair[3],native;
                double response[2]{};
                for(int l=0;l<total;l++){
                    double margin=window*uniform(),b=margin/S;
                    if(uniform()>std::exp(-b*b*.25)) continue;
                    double h=gauss(engine);
                    int s=h<-.5*b,r=h<.5*b;
                    double u=std::abs(h+.5*b),v=std::abs(h-.5*b);
                    bool first=(engine()&1)!=0;
                    for(int j=0;j<(l<size?controls:1);j++){
                        double a0=j==2?0:z[j].nu[s]*u;
                        double a1=j==2?0:z[j].nu[r]*v;
                        double f=-1./(1.+std::exp(margin+a0));
                        double g= 1./(1.+std::exp(margin-a1));
                        if(j==0){
                            if(kind>=11){
                                double baseline=1./(1.+std::exp(margin));
                                double hess=baseline*(1.-baseline);
                                response[s]+=.5*u*(kind==15?a0*hess:f+baseline);
                                response[r]+=.5*v*(kind==15?a1*hess:g-baseline);
                            }
                            if(first) native.add(s,u*f,b*f);
                            else native.add(r,v*g,-b*g);
                        }
                        if(l<size){
                            pair[j].add(s,.5*u*f,.5*b*f);
                            pair[j].add(r,.5*v*g,-.5*b*g);
                        }
                    }
                }
                if(kind>=11) for(int i=0;i<2;i++){
                    double correction=edit[kind-11]*(response[i]-B*kappa*z[0].nu[i]);
                    pair[0].add(i,correction,-z[0].nu[i]/S*correction);
                }
                for(int j=0;j<controls;j++){
                    if(j==2) for(int i=0;i<2;i++) pair[j].q[i]+=B*kappa*z[j].nu[i];
                    update(z[j],q,ds,pair[j],native,beta,eta,bias,tau,B,j==0);
                    if(elapsed>=2048) record(out+11*(run*controls+j),z[j],S);
                }
            }
        }
    }
}
