// Independent scalar implementation. All optimizer constants and operations use long double.
#include <algorithm>
#include <cmath>
#include <limits>

using Real = long double;
static_assert(std::numeric_limits<Real>::digits > 53);
constexpr int B=1024, N=6, never=16385;

extern "C" void wide(int start,int n,int k,const double *x,Real *state,int *event) {
    unsigned char mask[B];
    for(int t=start;t<start+n;++t,x+=2*B) {
        Real eta=.04L/std::sqrt(2.L)*(t/16384.L)*std::pow(.01L,t/524288.L);
        Real bias=1.L-std::pow(.999L,t+1);
        int K=2+3*k;
        Real original=state[K], slope=0.L;
        for(int r=0;r<N;++r) {
            Real *w=state+30*r,*m=w+10,*v=m+10;
            Real d[2]={w[8]-w[6],w[9]-w[7]},g[10]={},H=0;
            int *a=event+5*r;
            for(int i=0;i<B;++i) {
                Real u=x[i], y=x[i+B], sign=u>y ? -1.L : 1.L;
                Real p=std::max(0.L,w[0]*u),q=std::max(0.L,w[1]*u);
                Real f=std::max(0.L,w[0]*y+w[2]*p+w[3]*q);
                Real h=std::max(0.L,w[1]*y+w[4]*p+w[5]*q);
                unsigned char flags=(p>0)+2*(q>0)+4*(f>0)+8*(h>0);
                if(r==0) mask[i]=flags;
                else if(a[4]==never && mask[i]!=flags) a[4]=t;
                Real z=sign*(d[0]*f+d[1]*h), e=std::exp(-std::abs(z));
                Real dl=sign*(z>0 ? 1.L : e)/(1.L+e);
                Real b=f>0 ? dl*d[0] : 0.L, c=h>0 ? dl*d[1] : 0.L;
                g[0]+=b*y+(p>0 ? (b*w[2]+c*w[4])*u : 0.L);
                g[1]+=c*y+(q>0 ? (b*w[3]+c*w[5])*u : 0.L);
                g[2]+=b*p; g[3]+=b*q; g[4]+=c*p; g[5]+=c*q;
                g[8]+=dl*f; g[9]+=dl*h;
                if(r==0) {
                    Real path=k==0 ? (f>0 ? d[0]*p : 0.L) : (h>0 ? d[1]*q : 0.L);
                    H+=e*path*path/((1.L+e)*(1.L+e));
                }
            }
            g[6]=-g[8]; g[7]=-g[9];
            if(r==0) slope=std::abs(w[k]*d[k])/(16.L*std::sqrt(std::acos(-1.L)))-H/B;
            Real gap=0.,in=0.;
            for(int j=0;j<10;++j) {
                Real b=g[j]/B;
                if(r==5 && j==K && a[0]==never) b+=slope*(w[K]-original);
                m[j]=.9L*m[j]+.1L*b;
                v[j]=.999L*v[j]+.001L*b*b;
                w[j]=(1.L-.001L*eta)*w[j]-eta*m[j]/(std::sqrt(v[j]/bias)+1e-8L);
                gap=std::max(gap,std::abs(w[j]-state[j]));
                if(j<2) in=gap;
            }
            if(a[0]==never && gap>1e-9L) a[0]=t+1;
            if(a[1]==never && in>1e-9L) a[1]=t+1;
            if(a[2]==never && in>.01L) a[2]=t+1;
            if(a[3]==never && ((w[0]>0)!=(state[0]>0) || (w[1]>0)!=(state[1]>0))) a[3]=t+1;
        }
    }
}
