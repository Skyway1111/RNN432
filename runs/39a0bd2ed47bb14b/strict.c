#include <math.h>

// Each additional readout introduces at most 16 new ReLU intervals.
typedef struct { double l, r; } Range;

static double cdf(double x) { return 0.5*erfc(-x*0.7071067811865475244); }

static double prob(double l, double r) {
    if (r<=l) return 0.;
    return l>0 ? cdf(-l)-cdf(-r) : cdf(r)-cdf(l);
}

static double measure(double l, double r, const double *a, const double *o,
                      const double *b, const int *winner, int k) {
    Range u[66]={{l,r}}, v[66];
    int n = 1;
    for (int m=0; m<k && n; ++m,b+=16) {
        double cut[18]={l}, edge[16];
        int t=1;
        for (int j=0;j<16;j++) {
            edge[j] = a[j] ? -b[j]/a[j] : 0.;
            if (a[j] && l<edge[j] && edge[j]<r) {
                int i=t++;
                while (i>1 && cut[i-1]>edge[j]) { cut[i]=cut[i-1]; --i; }
                cut[i]=edge[j];
            }
        }
        cut[t]=r;
        int out=0, pos=0;
        for (int s=0;s<t && pos<n;s++) {
            double left=cut[s],right=cut[s+1];
            while (pos<n && u[pos].r<=left) ++pos;
            if (pos==n || right<=u[pos].l || left>=right) continue;
            double alpha[10]={0.},beta[10]={0.};
            for (int j=0;j<16;j++) {
                if (a[j]>0 ? edge[j]<=left : a[j]<0 ? edge[j]>=right : b[j]>0) {
                    for (int y=0;y<10;y++) {
                        alpha[y]+=a[j]*o[10*j+y];
                        beta[y]+=b[j]*o[10*j+y];
                    }
                }
            }
            int g=winner[m];
            for (int y=0;y<10 && left<right;y++) if (g!=y) {
                double da=alpha[g]-alpha[y],db=beta[g]-beta[y];
                if (da>0) left=fmax(left,-db/da);
                else if (da<0) right=fmin(right,-db/da);
                else if (db<=0) right=left;
            }
            for (int p=pos;p<n && u[p].l<right;p++) {
                double x=fmax(u[p].l,left),y=fmin(u[p].r,right);
                if (x<y) v[out++]=(Range){x,y};
            }
        }
        n=out;
        for (int i=0;i<n;i++) u[i]=v[i];
    }
    double z=0.;
    for (int i=0;i<n;i++) z+=prob(u[i].l,u[i].r);
    return z/prob(l,r);
}

void probabilities(int n, const double *a, const double *o, const double *b,
                   const int *y, const double *bounds, double *result) {
    for (int k=0;k<n;k++,b+=64,y+=4,bounds+=2,result+=2) {
        result[0]=measure(-INFINITY,bounds[0],a,o,b,y,4);
        result[1]=measure(bounds[1],INFINITY,a,o,b,y+2,2);
    }
}
