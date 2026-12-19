// Exact additive and pair ANOVA projections. Rows contain Gaussian quantiles.
#include <algorithm>

static inline double power(double u, int k) {
    double p = 1;
    for (int i=0; i<k; ++i) p *= u;
    return p;
}

extern "C" void pair(int rows, int n, const double *x, double *out) {
    const int m = n-2, stride = n*rows;
    for (int r=0; r<rows; ++r) {
        const double *u = x+r*n;
        double *a = out+r*n, *p = a+stride, *d = p+stride;
        double um[10], high[10];
        for (int i=0; i<n; ++i) {
            const double z = power(u[i], m-1);
            um[i] = z*u[i];
            high[i] = m*(1-u[i])*z;
            a[i] = n*(1-u[i])*um[i] - 1./(n-1);
        }
        for (int i=0; i<n; ++i) for (int j=0; j<i; ++j) {
            const int h = u[i]>=u[j] ? i:j, l = i+j-h;
            // Record the two visible slots relative to each unobserved one.
            const double rest = (1-high[h]-um[l])/m;
            const double ph = high[h]-rest-a[h], pl = um[l]-rest-a[l];
            p[h] += ph; p[l] += pl;
            const double s = u[h]+u[l]-1;
            const double z = s>0 ? power(s,m-1) : 0;
            const double cross = m*(u[h]-u[l])*z;
            const double dh = (m-1)*um[l] - m*(2*u[h]-1)*power(u[l],m-1) + s*z+cross;
            const double dl = s*z-cross, dr = -(dh+dl)/m;
            d[h] += dh-dr; d[l] += dl-dr;
            if (i==1 || (i==n-1 && j==n-2)) {
                double *sub = d+(i==1 ? stride : 2*stride);
                sub[h] = dh-dr; sub[l] = dl-dr;
                if (i==n-1) {
                    sub[stride+h] = ph; sub[stride+l] = pl;
                }
            }
        }
        for (int k=0; k<6; ++k) {
            double *v = a+k*stride, sum = 0;
            for (int i=0; i<n; ++i) sum += v[i];
            for (int i=0; i<n; ++i) v[i] -= sum/n;
        }
    }
}
