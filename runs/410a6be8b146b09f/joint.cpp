// Intersect eight decision regions in a single positive absolute-order triangle.
#include "../../az/median.cpp"

namespace {
struct Cube {
    const double *w;
    int k, teacher;
    double *out;
    int a, b, c;
    Layer h[8][4]{};

    void check(const Polygon &p, int s, int step, bool full) {
        if (s==8) {
            out[full] += 8*measure(p);
            return;
        }
        int gray = s^(s>>1);
        int sign[3] = {1-2*(gray&1),1-(gray&2),1-((gray&4)>>1)};
        auto &hh = h[s];
        if (step==12) {
            int t = teacher*sign[a]*(k>=2 ? sign[b] : 1)*(k==3 ? sign[c] : 1);
            int i = t>0 ? b : c, j = t>0 ? c : b;
            auto win = [&](const Polygon &cell,int other) {
                Vec v{};
                for (int m=0; m<4; ++m)
                    v = v+(w[20+4*i+m]-w[20+4*other+m])*hh[3][m];
                return split(cell,v).first;
            };
            auto cell = win(p,j);
            if (full && !cell.empty()) cell = win(cell,a);
            if (!cell.empty()) check(cell,s+1,0,full);
            return;
        }
        int t=step/4, i=step%4;
        Vec v{};
        for (int j=0; j<4; ++j) v = v+w[4+4*i+j]*hh[t][j];
        v[t] += sign[t]*w[i];
        auto [yes,no] = split(p,v);
        if (!yes.empty()) {
            hh[t+1][i] = v;
            check(yes,s,step+1,full);
        }
        if (!no.empty()) {
            hh[t+1][i] = {};
            check(no,s,step+1,full);
        }
    }

    void run() {
        for (a=0; a<3; ++a) for (b=0; b<3; ++b) if (b!=a) {
            c = 3-a-b;
            Polygon p(3);
            for (int i=0; i<3; ++i) {
                p[i][a] = 1;
                p[i][b] = i>0;
                p[i][c] = i>1;
            }
            if (dot(p[0],cross(p[1],p[2]))<0) std::swap(p[0],p[2]);
            check(p,0,0,false);
            check(p,0,0,true);
        }
    }
};
}
extern "C" void joint(int count,int k,int orientation,const double *p,double *out) {
    for (int i=0;i<count;++i) Cube{p+32*i,k,orientation,out+2*i}.run();
}
