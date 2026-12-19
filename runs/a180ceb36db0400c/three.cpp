// Same recurrence and substitution conventions as the pair tables.
#include "pairs.cpp"

static inline State advance(const Model &m, const Vec *ys, State h, int a, int b) {
    for (int t=a; t<b; ++t) h=step(m,recurrent(m,h),ys[t]);
    return h;
}

// Sum all 120 triples at once, keeping the eight draws separate.
extern "C" void summed(const Model *m, int blocks, const Vec *ys, const Vec *xs, double *dst) {
    for (int b=0; b<blocks; ++b,ys+=10,xs+=10,dst+=128) {
        State total{}, p{};
        for (int i=0;i<8;i++) {
            State a=step(*m,recurrent(*m,p),xs[i]);
            for (int j=i+1;j<9;j++) {
                State d=step(*m,recurrent(*m,a),xs[j]);
                for (int k=j+1;k<10;k++) {
                    State v=recurrent(*m,d);
                    State z=advance(*m,ys,step(*m,v,xs[k]),k+1,10);
                    for (int r=0;r<16;++r) total.h[r]+=z.h[r];
                    d=step(*m,v,ys[k]);
                }
                a=step(*m,recurrent(*m,a),ys[j]);
            }
            p=step(*m,recurrent(*m,p),ys[i]);
        }
        save<false>(dst,total);
    }
}

extern "C" void tensor(const Model *m, int blocks, const Vec *ys,
                       int i,int j,int k,int count,const double *grid,double *dst) {
    for (int b=0; b<blocks; ++b,ys+=10) {
        State p=recurrent(*m,advance(*m,ys,State{},0,i));
        double *out=dst;
        for (int u=0;u<count;u++) {
            auto a=step(*m,p,Vec{}+grid[u]);
            auto y=recurrent(*m,advance(*m,ys,a,i+1,j));
            for (int v=0;v<count;v++) {
                auto g=step(*m,y,Vec{}+grid[v]);
                auto z=recurrent(*m,advance(*m,ys,g,j+1,k));
                for (int r=0;r<count;r++,out+=16) {
                    auto h=step(*m,z,Vec{}+grid[r]);
                    save<true>(out,advance(*m,ys,h,k+1,10));
                }
            }
        }
    }
}

extern "C" void interpolate(int n, const double *u, const double *table, int m, double *out) {
    for (int a=0;a<n;a++,u+=3,out+=10) {
        int i=u[0], j=u[1], k=u[2];
        double p=u[0]-i, q=u[1]-j, r=u[2]-k;
        auto base=table+10*((i*m+j)*m+k);
        for (int s=0;s<4;s++) {
            auto y=base+10*m*((s/2)*m+(s%2));
            double w=(s<2 ? 1-p : p)*(s%2==0 ? 1-q : q);
            for (int d=0;d<10;d++) out[d]+=w*((1-r)*y[d]+r*y[d+10]);
        }
    }
}
