#include <algorithm>
#include <cmath>

namespace {
struct Region {
    double lo = 0, hi = 1;
    void add(int y, int j, double a, double b, double q0, double q1) {
        if (b == a) {
            if (a < 0 || (a == 0 && j < y)) hi = 0;
        } else {
            double x = q0 - a*((q1-q0)/(b-a));
            if (b > a) lo = std::max(lo, x);
            else hi = std::min(hi, x);
        }
    }
    double mass(int k) const {
        if (hi <= lo) return 0;
        double l = lo, h = hi;
        for (int j = 1; j < k; ++j) {l *= lo; h *= hi;}
        return h-l;
    }
    int contains(double q) const {return lo < q && q < hi;}
};
}

// Margins vary linearly in q. All non-growing competitors remain in the test.
// Secondary ablations freeze unmodeled margins at the median q^K.
extern "C" void linear(int n, const int* ranks, const int* count, const double* q,
                       const double* z0, const double* z1, double* result) {
    for (int i = 0; i < n; ++i, ranks += 10, q += 4, z0 += 10, z1 += 10, result += 9) {
        const int k = count[i], y = ranks[1], f = ranks[4];
        Region all, fifth, others;
        bool aHit = true, bHit = true;
        const double w = (q[2]-q[0])/(q[1]-q[0]);
        for (int j = 0; j < 10; ++j) if (j != y) {
            double a = z0[y]-z0[j], b = z1[y]-z1[j], c = a+(b-a)*w;
            aHit &= a>0 || (a==0 && y<j);
            bHit &= b>0 || (b==0 && y<j);
            all.add(y,j,a,b,q[0],q[1]);
            if (j == f) {
                fifth.add(y,j,a,b,q[0],q[1]);
                others.add(y,j,c,c,q[0],q[1]);
            } else {
                others.add(y,j,a,b,q[0],q[1]);
                fifth.add(y,j,c,c,q[0],q[1]);
            }
        }
        result[0] = all.mass(k);
        result[1] = fifth.mass(k);
        result[2] = others.mass(k);
        result[3] = (aHit+bHit)*.5;
        result[4] = all.contains(q[3]);
        result[5] = fifth.contains(q[3]);
        result[6] = others.contains(q[3]);
        result[7] = q[3] < q[2] ? aHit : bHit;
        result[8] = aHit == bHit ? aHit : result[0];
    }
}

namespace {
// CDF of the average of k independent uniforms. Reflect to avoid cancellation.
double mean_cdf(int k, double t) {
    if (t <= 0 || t >= 1) return t <= 0 ? 0 : 1;
    if (t > .5) return 1 - mean_cdf(k,1-t);
    constexpr int factorial[]{1,1,2,6,24,120,720};
    double r = 0, x = t*k;
    for (int j = 0; j < x; ++j) {
        double p = 1;
        for (int m=0; m<k; ++m) p *= x-j;
        r += (j&1 ? -p : p)/(factorial[j]*factorial[k-j]);
    }
    return r;
}

double mass(Region r, int k, int use_sum) {
    if (r.hi <= r.lo) return 0;
    return use_sum ? mean_cdf(k,r.hi)-mean_cdf(k,r.lo) : r.mass(k);
}
}

extern "C" void compact(int n, int use_sum, const int* ranks, const int* count, const double* q,
                        const double* z0, const double* z1, double* result) {
    for (int i=0;i<n;++i, ranks+=10, q+=2, z0+=10, z1+=10, result+=6) {
        const int y = ranks[1], f = ranks[4], k = count[i];
        Region all, no5, line, lineNo;
        double m0 = 1e300, m1 = 1e300, n0 = 1e300, n1 = 1e300;
        bool good0 = true, good1 = true, pass0 = true, pass1 = true;
        for (int j=0;j<10;++j) if (j!=y) {
            double a = z0[y]-z0[j], b = z1[y]-z1[j];
            m0 = std::min(a,m0); m1 = std::min(b,m1);
            bool ok0 = a>0 || (a==0 && y<j), ok1 = b>0 || (b==0 && y<j);
            good0 &= ok0; good1 &= ok1;
            all.add(y,j,a,b,q[0],q[1]);
            if (j!=f) {
                n0 = std::min(a,n0); n1 = std::min(b,n1);
                no5.add(y,j,a,b,q[0],q[1]);
                pass0 &= ok0; pass1 &= ok1;
            }
        }
        line.add(0,1,m0,m1,q[0],q[1]);
        lineNo.add(0,1,n0,n1,q[0],q[1]);
        result[0] = mass(all,k,use_sum);
        result[1] = mass(no5,k,use_sum)-result[0];
        result[2] = .5*(good0+good1);
        result[3] = .5*(pass0+pass1)-result[2];
        result[4] = (m0==0 && m1==0) ? .5*(good0+good1) : mass(line,k,use_sum);
        result[5] = ((n0==0 && n1==0) ? .5*(pass0+pass1) : mass(lineNo,k,use_sum))-result[4];
    }
}
