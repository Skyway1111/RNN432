// Hoeffding components of N and N−Z. See research/findings/orders.md.
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
constexpr int N=16;

double power(double a, int l) {
    double r=1;
    for (; l; l>>=1, a*=a) if (l&1) r*=a;
    return r;
}

struct Pair {
    double n=0, d=0;  // Runner-up probability and contrast with the disjoint teacher.
    Pair& operator+=(Pair x) {n+=x.n; d+=x.d; return *this;}
    Pair operator-(Pair x) const {return {n-x.n,d-x.d};}
    Pair operator*(double s) const {return {n*s,d*s};}
};
}

extern "C" void project(int m, int n, int degree, const double *x, double *out) {
    int C[N+1][N+1]{};
    for (int i=0; i<=n; ++i) {
        C[i][0]=1;
        for (int j=1; j<=i; ++j) C[i][j]=C[i-1][j-1]+C[i-1][j];
    }
    for (int row=0; row<m; ++row, x+=n, out+=2*n*degree) {
        int order[N];
        std::iota(order,order+n,0);
        std::sort(order,order+n,[&](int i,int j){return x[i]==x[j] ? i>j : x[i]>x[j];});
        double u[N]{};
        for (int i=0; i<n; ++i) u[i]=x[order[i]];
        // Count eligible fourth and later observations in the third-place event.
        int eligible[N][N]{};
        if (degree>=4) for (int i=0; i<n; ++i) {
            int p=i+1;
            for (int h=i+2; h<n; ++h) {
                p=std::max(p,h+1);
                while (p<n && u[p]>=u[i]+u[h]-1) ++p;
                eligible[i][h]=n-p;
            }
        }
        Pair sum[N+1][N]{};
        for (int k=1; k<=degree; ++k) {
            int L=n-k;
            // base starts uniform across positions. tail updates suffixes of sorted indices.
            Pair base{-double(C[n][k])/n,0}, tail[N]{};
            if (L==0) {
                sum[k][1]={1,1};
                sum[k][u[0]+u[2]<1+u[3]?0:2].d=-1;
            } else {
                for (int i=0; i<=L; ++i) {
                    double a=u[i], first=L*(1-a)*power(a,L-1);
                    if (k==1) {
                        double rest=(1-first)/L;
                        base.n+=rest;
                        sum[k][i].n+=first-rest;
                        continue;
                    }
                    // Group observed sets by their largest two or three quantiles.
                    for (int j=i+1; j<=L+1; ++j) {
                        double b=u[j], b0=power(b,L-1), s=a+b-1;
                        double v=((L-1)*b-L*(2*a-1))*b0;
                        double shift=L*(a-b)*power(std::max(0.,s),L-1);
                        for (int h=j+1; h<=(k==2 ? j+1 : L+2); ++h) {
                            double c=k==2 ? 0 : u[h];
                            double r=power(std::max(s,c),L);
                            double g=power(std::max(a+c-1,0.),L);
                            double delta=s>c ? shift : 0;
                            Pair f{first,v+r-power(c,L)+delta}, t{b*b0,r-delta};
                            Pair unknown{(1-f.n-t.n)/L,-(f.d+t.d)/L};
                            int count=1;
                            if (k>=3) {
                                count=C[n-h-1][k-3];
                                if (k>3) g*=C[eligible[i][h]][k-3];
                                sum[k][h]+=unknown*(-count);
                                sum[k][h].d-=g;
                                if (h+1<n) tail[h+1]+=unknown*(C[n-h-2][k-3]-count);
                            }
                            base+=unknown*count;
                            sum[k][i]+=(f-unknown)*count;
                            sum[k][i].d+=g;
                            sum[k][j]+=(t-unknown)*count;
                        }
                    }
                }
            }
            // Each order l<k appears once for every k-set containing its l inputs.
            for (int i=0; i<n; ++i) {
                base+=tail[i];
                Pair &v=sum[k][i];
                v+=base;
                for (int l=1; l<k; ++l) v+=sum[l][i]*(-C[n-l][k-l]);
                out[(k-1)*n+order[i]]=v.n;
                out[(degree+k-1)*n+order[i]]=v.d;
            }
        }
    }
}
