// Forward and BPTT adapted from output-credit be218b1 recurrent.cpp.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512;
constexpr int B = 8, D = 16, N = 10, P = 432;
using Block = V[B];
using Tape = Block[D][N];
struct W { float a[D], r[D][D], o[N][D]; };
struct Learner { W w, m, v; };
enum Mode { NATIVE, UPPER, MEAN, REVERSE, LENGTH, GLOBAL, RAW, FIXED, INDEPENDENT, IDEAL };
static_assert(sizeof(W)==P*sizeof(float));

extern "C" V _ZGVeN16v_expf(V);
extern "C" V _ZGVeN16v_erfcf(V);
static inline V scalar(float a) { return _mm512_set1_ps(a); }
static inline V bigger(V a,V b) { return _mm512_max_ps(a,b); }
static inline V smaller(V a,V b) { return _mm512_min_ps(a,b); }
static inline V where(__v16si m,V t,V f) { return m ? t : f; }
static inline V sf(V t) { return _ZGVeN16v_erfcf(t*scalar(.7071067811865475f))*scalar(.5f); }
static inline float sum(V v) { return _mm512_reduce_add_ps(v); }

struct Batch {
    Tape h, adj;
    Block x[N];
    Block p[N], label, u, ia;

    void inputs(const float *q,int stride,bool edit) {
        for(int k=0;k<B;++k) {
            V M=scalar(-1.e30f), S=M, a=scalar(0), b=a;
            for(int t=0;t<N;++t) {
                V v=x[t][k]=_mm512_loadu_ps(q+t*stride+16*k);
                if(t==9) {
                    label[k]=where(v>=M,a,where(v>=S,scalar(9),b));
                    if(edit) {
                        V H=sf(M), Q=sf(S);
                        u[k]=where(v>=S,where(v>=M,scalar(1),scalar(0))-H/Q,scalar(0));
                        ia[k]=a;
                    }
                } else {
                    b=where(v>=M,a,where(v>=S,scalar(t),b));
                    a=where(v>=M,scalar(t),a);
                    S=bigger(S,smaller(v,M));
                    M=bigger(M,v);
                }
            }
        }
    }

    void forward(const W &w) {
        for(int t=0;t<N;++t) for(int i=0;i<D;++i) {
            Block z;
            for(int k=0;k<B;++k) z[k]=x[t][k]*scalar(w.a[i]);
            if(t) for(int j=0;j<D;++j) {
                V a=scalar(w.r[i][j]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,h[j][t-1][k],z[k]);
            }
            for(int k=0;k<B;++k) h[i][t][k]=bigger(z[k],scalar(0));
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
            for(int k=0;k<B;++k) adj[i][t][k]=where(h[i][t][k]>scalar(0),z[k],scalar(0));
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

    void direction(const W &w,int j,int mode,float *d) const {
        float col[D]={};
        float veto=0;
        for(int i=0;i<N;++i) {
            col[i]=w.o[i][j]-w.o[9][j];
            veto+=col[i]/9;
        }
        Block f;
        for(int k=0;k<B;++k) {
            if(mode==INDEPENDENT || mode==IDEAL) {
                // Integrate fictitious independent leaders, or assume T=M.
                float a=w.a[j];
                V mass=scalar(1.f/30);
                if(mode==INDEPENDENT && a!=0) {
                    V p=scalar(0);
                    for(int i=0;i<D;++i) p=_mm512_fmadd_ps(scalar(w.r[j][i]),h[i][8][k],p);
                    V q=sf(-p/scalar(a)), t=scalar(1)-q, b=t*t;
                    b=b*b;
                    mass=scalar(.5f)*q*t*b*b;
                }
                f[k]=mass*scalar(veto*((a>0)-(a<0)));
            } else {
                V v=scalar(1);
                if(mode==UPPER) v=u[k]*_mm512_permutexvar_ps(_mm512_cvttps_epi32(ia[k]),_mm512_loadu_ps(col));
                f[k]=where(h[j][9][k]>scalar(0),v,scalar(0));
            }
        }
        for(int i=0;i<D;++i) {
            V z=scalar(0);
            for(int k=0;k<B;++k) z=_mm512_fmadd_ps(h[i][8][k],f[k],z);
            d[i]+=sum(z);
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

static double norm(const float *a) {
    double q=0;
    for(int i=0;i<D;++i) q+=double(a[i])*a[i];
    return std::sqrt(q);
}

// Signed removed gradient norm, row step, remaining step, unmapped steps, fallback.
struct Log { double dose,row,rest,row0,rest0,empty; };

static void match(int j,bool global,const W &old,W &w,Log &out,const Log *target) {
    int start=16+j*D;
    auto a=(const float*)&old; auto b=(float*)&w;
    for(int pass=0;;++pass) {
        double r=0,u=0;
        for(int k=0;k<P;++k) {
            double d=double(b[k])-a[k];
            if(k>=start && k<start+D) r+=d*d;
            else u+=d*d;
        }
        out.row=std::sqrt(r);
        out.rest=std::sqrt(u);
        if(pass) return;
        out.row0=out.row;
        out.rest0=out.rest;
        if(!target) return;
        double x=target->row/out.row,y=target->rest/out.rest;
        if(global) x=y=std::hypot(target->row,target->rest)/std::hypot(out.row,out.rest);
        for(int k=0;k<P;++k) b[k]=a[k]+(double(b[k])-a[k])*(k>=start && k<start+D?x:y);
    }
}

extern "C" void train(Learner *s,int t,int count,const float *x,int mode,int j,
                      const Log *targets,Log *logs,float *first_gradient) {
    Batch batch;
    constexpr int n=1024;
    for(int k=0;k<count;++k) {
        W g={};
        float d[D]={};
        bool edited=mode==UPPER || mode==MEAN || mode==REVERSE || mode==RAW || mode>=FIXED;
        for(int b=0;b<n;b+=16*B) {
            batch.inputs(x+k*n*N+b,n,mode==UPPER);
            batch.forward(s->w);
            batch.backward(s->w,g);
            if(edited) batch.direction(s->w,j,mode,d);
        }
        for(int i=0;i<P;++i) ((float*)&g)[i]/=n;
        Log z={};
        if(edited) {
            if(mode==UPPER || mode>=INDEPENDENT) {
                for(auto &v:d) v/=n;
            } else {
                double m=norm(d);
                if(m==0) { m=1; d[j]=1; z.empty=1; }
                double a=targets[k].dose;
                if(mode==FIXED) a=std::copysign(a,s->w.a[j]);
                for(auto &v:d) v*=(mode==REVERSE?-a:a)/m;
            }
            double q=0;
            for(int i=0;i<D;++i) { g.r[j][i]+=d[i]; q+=d[i]; }
            z.dose=std::copysign(norm(d),q);
        }
        if(!k && first_gradient) std::copy_n((float*)&g,P,first_gradient);
        W old=s->w;
        adam(t+k,*s,g);
        if(logs) {
            match(j,mode==GLOBAL,old,s->w,z,mode==UPPER||mode==NATIVE||mode==RAW||mode>=INDEPENDENT?nullptr:targets+k);
            logs[k]=z;
        }
    }
}
