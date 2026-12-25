// az/learner.cpp with one addition: where pass[unit][step] is set, the unit hands its drive on without the ReLU.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512;
constexpr int B = 8, D = 16, N = 10, P = 432;
using Block = V[B];
using Tape = Block[D][N];
namespace {
struct W { float a[D], r[D][D], o[N][D]; };
struct Learner { W w, m, v; };
static_assert(sizeof(W)==P*sizeof(float) && sizeof(Learner)==3*sizeof(W));

extern "C" V _ZGVeN16v_expf(V);
static inline V scalar(float a) { return _mm512_set1_ps(a); }
static inline V bigger(V a,V b) { return _mm512_max_ps(a,b); }
static inline V smaller(V a,V b) { return _mm512_min_ps(a,b); }
static inline V where(__v16si m,V t,V f) { return m ? t : f; }
static inline float sum(V v) { return _mm512_reduce_add_ps(v); }

struct Batch {
    const float *pass;
    Tape h, adj;
    Block x[N];
    Block p[N], label;

    void inputs(const float *q,int stride) {
        for(int k=0;k<B;++k) {
            V M=scalar(-INFINITY), S=M, a=scalar(0), b=a;
            for(int t=0;t<N;++t) {
                V v=x[t][k]=_mm512_loadu_ps(q+t*stride+16*k);
                if(t==9) {
                    label[k]=where(v>=M,a,where(v>=S,scalar(9),b));
                } else {
                    b=where(v>=M,a,where(v>=S,scalar(t),b));
                    a=where(v>=M,scalar(t),a);
                    S=bigger(S,smaller(v,M));
                    M=bigger(M,v);
                }
            }
        }
    }

    void logits(const W &w) {
        for(int t=0;t<N;++t) for(int i=0;i<D;++i) {
            Block z;
            for(int k=0;k<B;++k) z[k]=x[t][k]*scalar(w.a[i]);
            if(t) for(int j=0;j<D;++j) {
                V a=scalar(w.r[i][j]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,h[j][t-1][k],z[k]);
            }
            for(int k=0;k<B;++k) h[i][t][k]=pass[i*N+t] ? z[k] : bigger(z[k],scalar(0));
        }
        for(int i=0;i<N;++i) {
            Block z={};
            for(int j=0;j<D;++j) {
                V a=scalar(w.o[i][j]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,h[j][9][k],z[k]);
            }
            for(int k=0;k<B;++k) p[i][k]=z[k];
        }
    }

    void forward(const W &w) {
        logits(w);
        for(int k=0;k<B;++k) {
            V m=p[0][k], den=scalar(0);
            for(int i=1;i<N;++i) m=bigger(m,p[i][k]);
            for(int i=0;i<N;++i) den+=(p[i][k]=_ZGVeN16v_expf(p[i][k]-m));
            V scale=scalar(1)/den;
            for(int i=0;i<N;++i) p[i][k]=p[i][k]*scale-where(label[k]==scalar(i),scalar(1),scalar(0));
        }
    }

    void backward(const W &w,W &g) {
        for(int t=9;t>=0;--t) for(int i=0;i<D;++i) {
            Block z={};
            if(t==9) for(int j=0;j<N;++j) {
                V a=scalar(w.o[j][i]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,p[j][k],z[k]);
            } else for(int j=0;j<D;++j) {
                V a=scalar(w.r[j][i]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,adj[j][t+1][k],z[k]);
            }
            for(int k=0;k<B;++k) adj[i][t][k]=pass[i*N+t] ? z[k] : where(h[i][t][k]>scalar(0),z[k],scalar(0));
        }
        for(int i=0;i<D;i+=2) {
            V ax=scalar(0), bx=ax;
            for(int k=0;k<B;++k) {
                ax=_mm512_fmadd_ps(x[0][k],adj[i][0][k],ax);
                bx=_mm512_fmadd_ps(x[0][k],adj[i+1][0][k],bx);
            }
            for(int j=0;j<D;j+=8) {
                V s[8]={}, r[8]={};
                for(int t=1;t<N;++t) for(int k=0;k<B;++k) {
                    V a=adj[i][t][k], b=adj[i+1][t][k];
                    if(!j) {
                        ax=_mm512_fmadd_ps(x[t][k],a,ax);
                        bx=_mm512_fmadd_ps(x[t][k],b,bx);
                    }
                    #pragma GCC unroll 8
                    for(int l=0;l<8;++l) {
                        V prev=h[j+l][t-1][k];
                        s[l]=_mm512_fmadd_ps(prev,a,s[l]);
                        r[l]=_mm512_fmadd_ps(prev,b,r[l]);
                    }
                }
                for(int l=0;l<8;++l) {
                    g.r[i][j+l]+=sum(s[l]); g.r[i+1][j+l]+=sum(r[l]);
                }
            }
            g.a[i]+=sum(ax);
            g.a[i+1]+=sum(bx);
        }
        for(int i=0;i<N;++i) for(int j=0;j<D;++j) {
            V out=scalar(0);
            for(int k=0;k<B;++k) out=_mm512_fmadd_ps(h[j][9][k],p[i][k],out);
            g.o[i][j]+=sum(out);
        }
    }

};

static void adam(int t,Learner &s,const W &grad) {
    auto w=(float*)&s.w, m=(float*)&s.m, v=(float*)&s.v;
    auto g=(const float*)&grad;
    float lr=.01*std::min(t/16384.,1.)*std::max(std::pow(.01,2.*t/1048576.),.01);
    float eta=lr/(1.-std::pow(.9,t+1));
    float scale=1./std::sqrt(1.-std::pow(.999,t+1));
    for(int i=0;i<P;++i) {
        m[i]+=.1f*(g[i]-m[i]);
        v[i]=.999f*v[i]+.001f*g[i]*g[i];
        w[i]=(1-.001f*lr)*w[i]-eta*m[i]/(std::sqrt(v[i])*scale+1.e-8f);
    }
}
}  // namespace

extern "C" void passing_advance(Learner *s,int t,int count,int n,const float *x,const float *pass) {
    Batch batch;
    batch.pass=pass;
    for(int k=0;k<count;++k) {
        W g={};
        for(int b=0;b<n;b+=16*B) {
            batch.inputs(x+b,n);
            batch.forward(s->w);
            batch.backward(s->w,g);
        }
        for(int i=0;i<P;++i) ((float*)&g)[i]/=n;
        adam(t+k,*s,g);
        x+=N*n;
    }
}
