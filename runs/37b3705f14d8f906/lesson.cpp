// Sum inclusion-exclusion over the 28 triples ending in slot nine.
#include <algorithm>

extern "C" void lesson(int n, const double *x, double *out) {
    for (; n; --n, x+=10, out+=10) {
        double base = -2.8;
        double first[4][9], second[4][9];
        for (int i=0; i<9; ++i) {
            double u=x[i], cube=u*u*u, p=cube*cube;
            for (int k=3; k>=1; --k) {
                first[k][i]=(10-k)*(1-u)*p;
                p*=u;
                second[k][i]=p;
            }
        }
        auto add = [&](double weight, int i, int j=-1, int k=-1) {
            int m=1+(j>=0)+(k>=0);
            auto order = [&](int &a, int &b) {
                if (x[a]<x[b] || (x[a]==x[b] && a<b)) std::swap(a,b);
            };
            if (j>=0) order(i,j);
            if (k>=0) { order(j,k); order(i,j); }
            double a=first[m][i], b=j>=0 ? second[m][j] : 0.;
            double rest=(1-a-b)/(10-m);
            base+=weight*rest;
            out[i]+=weight*(a-rest);
            if (j>=0) out[j]+=weight*(b-rest);
            if (k>=0) out[k]-=weight*rest;
        };
        add(28,8);
        for (int i=0; i<8; ++i) {
            add(7,i);
            add(-7,i,8);
            for (int j=0; j<i; ++j) {
                add(1,i,j,8);
                add(-1,i,j);
            }
        }
        for (int i=0; i<10; ++i) out[i]+=base;
    }
}
