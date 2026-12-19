// Sparse, equal-cost close-pair refinements and hard-label loss.
#include <algorithm>
#include <cmath>
#include <cstdint>
using std::min;
using std::max;

struct Cell {
    int row, edge;
    float g[8];
};

extern "C" int design(int n, const float* x, Cell* out, int size, int mode) {
    int id = 0;
    for (int r=0; r<n; r++, x+=10) {
        int edge = 0;
        for (int i=0; i<10; i++) for (int j=i+1; j<10; j++,edge++) {
            float u = min(x[i],x[j]), h = u - 2*std::abs(x[i]-x[j]);
            if (h<=0) continue;
            if (id>=size) return -1;
            auto& c = out[id++];
            c.row = r;
            c.edge = edge;
            int t=0;
            for (int k=0; k<10; k++) {
                if (k==i || k==j) continue;
                constexpr float knots[] = {-.25f,-.12f,-.065f,-.025f,.0f,.04f,.085f,.18f};
                float z = mode==2 ? x[i]-x[j] : x[k];
                float cut = mode==2 ? knots[t] : .92f;
                float g = min(h, max(0.f,(z-cut*u)*10));
                c.g[t++] = g;
            }
        }
    }
    return id;
}

extern "C" double objective(int n, const int *pairs, int count, const Cell* cells,
                             const float* beta, float* grad, const int* y,
                             float* logits, float cap, bool predict) {
    for(int r=0;r<count;r++) {
        auto& c = cells[r];
        auto w = beta+8*c.edge;
        float d=0;
        for (int k=0;k<8;k++) d+=c.g[k]*w[k];
        auto z=logits+10*c.row;
        z[pairs[2*c.edge]]+=d;
        z[pairs[2*c.edge+1]]-=d;
    }
    if (predict) return 0;
    double sum=0;
    for(int r=0;r<n;r++) {
        float* z=logits+10*r;
        float m=*std::max_element(z,z+10), d=m-z[y[r]];
        float p=0;
        for(int j=0;j<10;j++) {
            z[j]=std::exp(z[j]-m);
            p+=z[j];
        }
        float L=d+std::log(p);
        float a=cap>0 ? std::exp(-L/cap) : 1;
        sum+=cap>0 ? (1-a)*cap : L;
        float s=a/p;
        for(int j=0;j<10;j++) z[j]*=s;
        z[y[r]]-=a;
    }
    for(int r=0;r<count;r++) {
        auto& c=cells[r];
        auto dw=grad+8*c.edge;
        auto z=logits+10*c.row;
        float a=z[pairs[2*c.edge]]-z[pairs[2*c.edge+1]];
        for (int k=0;k<8;k++) dw[k]+=a*c.g[k];
    }
    return sum;
}
