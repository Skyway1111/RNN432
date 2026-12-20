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
