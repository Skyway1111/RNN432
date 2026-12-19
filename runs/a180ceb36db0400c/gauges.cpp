// Conditional tables for scores that leave every strict winner unchanged.
#include "three.cpp"

static inline Vec rms(Vec sum) {
    Vec scale;
    for (int t=0;t<8;t++) scale[t] = sum[t]>0 ? 1./__builtin_sqrt(sum[t]/10) : 1.;
    return scale;
}

static inline void accumulate(const double *read, const State &s, Vec radius, double *out) {
    Vec z[10]{}, sum{};
    Vec a = Vec{}-1.e200, b=a, c=a;
    for (int j=0;j<16;j++)
        for (int i=0;i<10;i++) z[i]+=read[i*16+j]*s.h[j];
    for (int i=0;i<10;i++) {
        Vec v=z[i];
        sum += v*v;
        Vec x = a>v ? v : a;
        a = a>v ? a : v;
        Vec y = b>x ? x : b;
        b = b>x ? b : x;
        c = c>y ? c : y;
    }
    Vec angular=rms(radius), unit=rms(sum);
    for (int i=0;i<10;i++) {
        Vec scores[] = {z[i], z[i]*angular, z[i]*unit, z[i]>c ? z[i] : c};
        for (int g=0;g<4;g++) {
            Vec v=scores[g];
            out[10*g+i] += ((v[0]+v[4])+(v[1]+v[5]))+((v[2]+v[6])+(v[3]+v[7]));
        }
    }
    Vec v = z[9]<c ? c-z[9] : Vec{};
    out[40] += ((v[0]+v[4])+(v[1]+v[5]))+((v[2]+v[6])+(v[3]+v[7]));
}

extern "C" void variants(const Model *m, const double *read, int blocks, const Vec *ys,
                         int i, int j, int k, const double *grid, double *out) {
    for (int b=0; b<blocks; ++b,ys+=10) {
        Vec r{};
        for (int t=0;t<10;t++) if (t!=i && t!=j) r+=ys[t]*ys[t];
        State p=advance(*m,ys,State{},0,i);
        if (i==10) {
            accumulate(read,p,r,out);
            continue;
        }
        auto z=recurrent(*m,p);
        for (int u=0;u<k;u++) {
            auto h=advance(*m,ys,step(*m,z,Vec{}+grid[u]),i+1,j);
            auto q=r+grid[u]*grid[u];
            if (j==10) {
                accumulate(read,h,q,out+41*u);
                continue;
            }
            auto a=recurrent(*m,h);
            for (int v=0;v<k;v++) {
                auto d=advance(*m,ys,step(*m,a,Vec{}+grid[v]),j+1,10);
                accumulate(read,d,q+grid[v]*grid[v],out+41*(u*k+v));
            }
        }
    }
}
