// Order rows once by the first input sign. In each half, the two upstream
// gradients need just sum(e x) and sum(e y) on each open final gate.
#include <immintrin.h>
using V=__m512d;
static inline V splat(double x) { return _mm512_set1_pd(x); }
struct alignas(64) Group { double x[batch],y[batch]; int size; };
struct Inputs {
    Group group[2];
    void order(const double *xy, int count=batch) {
        group[0].size=group[1].size=0;
        for(int k=0;k<count;k+=8) {
            V x=_mm512_loadu_pd(xy+k),y=_mm512_loadu_pd(xy+batch+k);
            int positive=_mm512_cmp_pd_mask(x,splat(0.),_CMP_GT_OQ);
            for(int s=0;s<2;s++) {
                auto &g=group[s];
                int mask=s?positive:255-positive;
                _mm512_mask_compressstoreu_pd(g.x+g.size,mask,x);
                _mm512_mask_compressstoreu_pd(g.y+g.size,mask,y);
                g.size+=__builtin_popcount(mask);
            }
        }
        for(auto &g:group) while(g.size%8) {
            g.x[g.size]=g.y[g.size]=0.;
            g.size++;
        }
    }
};

// exp(z) for z<=0. Range reduction using a split log 2, Taylor through 13.
static inline V exponential(V z) {
    z=_mm512_max_pd(z,splat(-746.));
    V m=_mm512_roundscale_pd(z*M_LOG2E,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    V r=_mm512_fnmadd_pd(m,splat(0x1.62e42fefa39efp-1),z);
    r=_mm512_fnmadd_pd(m,splat(0x1.abc9e3b39803fp-56),r);
    V r2=r*r,r4=r2*r2,r8=r4*r4;
    V p=1.+r+r2*(.5+r*(1./6));
    V q=(1./24)+r*(1./120)+r2*((1./720)+r*(1./5040));
    V u=(1./40320)+r*(1./362880)+r2*((1./3628800)+r*(1./39916800));
    V v=(1./479001600)+r*(1./6227020800);
    return _mm512_scalef_pd((p+r4*q)+r8*(u+r4*v),m);
}

static __attribute__((noinline,noclone)) void backward(const double *w,const Inputs &in,double *g) {
    std::fill_n(g,10,0.);
    double a=w[0],b=w[1],d=w[8]-w[6],e=w[9]-w[7];
    for(int s=0;s<2;s++) {
        auto &f=in.group[s];
        bool i=s?a>0:a<0,j=s?b>0:b<0;
        double h=i?a:0,l=j?b:0,c=h*w[2]+l*w[3],k=h*w[4]+l*w[5];
        V xx0={},yy0={},xx1={},yy1={},o0={},o1={};
        for(int j0=0;j0<f.size;j0+=8) {
            V x=_mm512_load_pd(f.x+j0), y=_mm512_load_pd(f.y+j0);
            V u=_mm512_max_pd(x*c+y*a,splat(0.)),v=_mm512_max_pd(x*k+y*b,splat(0.));
            V t=_mm512_mask_blend_pd(_mm512_cmp_pd_mask(y,x,_CMP_LT_OQ),splat(1.),splat(-1.));
            V z=t*(u*d+v*e),p=exponential(-_mm512_abs_pd(z));
            V q=_mm512_mask_mul_pd(t,_mm512_cmp_pd_mask(z,splat(0.),_CMP_LE_OQ),t,p)/(1.+p);
            V h0=_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(u,splat(0.),_CMP_GT_OQ),q);
            V h1=_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(v,splat(0.),_CMP_GT_OQ),q);
            xx0+=x*h0; yy0+=y*h0; xx1+=x*h1; yy1+=y*h1;
            o0+=q*u; o1+=q*v;
        }
        double r=d*_mm512_reduce_add_pd(xx0),p=e*_mm512_reduce_add_pd(xx1);
        g[0]+=d*_mm512_reduce_add_pd(yy0)+(i?r*w[2]+p*w[4]:0.);
        g[1]+=e*_mm512_reduce_add_pd(yy1)+(j?r*w[3]+p*w[5]:0.);
        g[2]+=r*h; g[3]+=r*l; g[4]+=p*h; g[5]+=p*l;
        g[8]+=_mm512_reduce_add_pd(o0); g[9]+=_mm512_reduce_add_pd(o1);
    }
    g[6]=-g[8]; g[7]=-g[9];
    for(int k=0;k<10;k++) g[k]/=batch;
}
