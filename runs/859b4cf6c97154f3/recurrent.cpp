// FP32 CPU implementation of the 16 x 10 learner. Each vector holds 16 examples.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512;
constexpr int B = 8, D = 16, N = 10, P = 432, K = 7;
using Block = V[B];
using Tape = Block[D][N+1];
struct W { float a[D], r[D][D], o[N][D]; };
struct Learner { W w, m, v; };
struct Removal { float u[D], d[D], vu[D], vd[D], mean[D], eu[D], ed[D]; };
static_assert(sizeof(W)==P*sizeof(float) && sizeof(Removal)==K*D*sizeof(float));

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
    Block p[N], label, u, d, ia, ib, hs, hm;

    void inputs(const float *q,int stride,bool edit) {
        for(int k=0;k<B;++k) {
            V M=scalar(-1.e30f), S=M, a=scalar(0), b=a;
            for(int t=0;t<N;++t) {
                V v=x[t][k]=_mm512_loadu_ps(q+t*stride+16*k);
                if(t==9) {
                    label[k]=where(v>=M,a,where(v>=S,scalar(9),b));
                    if(edit) {
                        V H=hm[k]=sf(M), Q=hs[k]=sf(S), C=Q-H;
                        u[k]=where(v>=S,where(v>=M,scalar(1),scalar(0))-H/Q,scalar(0));
                        d[k]=where(v<M,where(v>=S,scalar(1),scalar(0))-C/(scalar(1)-H),scalar(0));
                        ia[k]=a; ib[k]=b;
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

    void credit(const W &w,int j,float *r,int kind,unsigned short *mask,bool integrate) {
        Block f[K];
        float col[16]={}, v=0;
        for(int i=0;i<N;++i) {
            col[i]=w.o[i][j]-w.o[9][j];
            v+=col[i]/9;
        }
        for(int k=0;k<B;++k) {
            __mmask16 gate=_mm512_cmp_ps_mask(h[j][9][k],scalar(0),_CMP_GT_OQ);
            if(!kind) mask[k]=gate;
            if(kind==5||kind==6) gate=mask[k];
            V up=_mm512_maskz_mov_ps(gate,u[k]);
            V down=_mm512_maskz_mov_ps(gate,d[k]);
            V ca=_mm512_permutexvar_ps(_mm512_cvttps_epi32(ia[k]),_mm512_loadu_ps(col));
            V cb=_mm512_permutexvar_ps(_mm512_cvttps_epi32(ib[k]),_mm512_loadu_ps(col));
            f[0][k]=up*ca;
            f[1][k]=-down*cb;
            f[2][k]=up*scalar(v);
            f[3][k]=-down*scalar(v);
            f[4][k]=(kind==4||kind==7||kind==12||kind==13) ? _mm512_maskz_mov_ps(gate,scalar(1)) : scalar(1);
            if(integrate) {
                V rz=scalar(0);
                for(int l=0;l<D;++l) rz=_mm512_fmadd_ps(scalar(w.r[j][l]),h[l][8][k],rz);
                V H=hm[k], Q=hs[k], C=Q-H;
                V E=sf(-rz/scalar(w.a[j]!=0?w.a[j]:1));
                V t=scalar((w.a[j]>0)-(w.a[j]<0));
                V ubar=smaller(bigger(Q-E,scalar(0))*H,C*E)/Q;
                V dbar=smaller(bigger(E-H,scalar(0))*(scalar(1)-Q),C*(scalar(1)-E))/(scalar(1)-H);
                f[5][k]=t*ca*ubar;
                f[6][k]=-t*cb*dbar;
            }
        }
        for(int a=0;a<(integrate?K:5);++a) for(int l=0;l<D;++l) {
            V z=scalar(0);
            for(int k=0;k<B;++k) z=_mm512_fmadd_ps(f[a][k],h[l][8][k],z);
            r[a*D+l]+=sum(z);
        }
    }
};

static float norm(const float *x) {
    float z=0;
    for(int i=0;i<D;++i) z+=x[i]*x[i];
    return std::sqrt(z);
}

// Odd modes use the upper contrast, even modes the lower. See model.py for arms.
static void modify(int mode,int j,const W &w,const Removal &b,float dose,float *delta) {
    if(!mode) return;
    int kind=(mode+1)/2;
    bool upper=mode&1;
    const auto raw=upper?b.u:b.d, binary=upper?b.vu:b.vd, integrated=upper?b.eu:b.ed;
    float v=0;
    for(int i=0;i<9;++i) v+=w.o[i][j]-w.o[9][j];
    float sign=std::copysign(1.f,w.a[j]*v)*(upper?1:-1);
    float nr=norm(raw), nb=norm(binary), nm=norm(b.mean);
    for(int i=0;i<D;++i) {
        float self=(i==j)*sign;
        float generic=nm>0?sign*b.mean[i]/nm:self;
        float z=raw[i];
        switch(kind) {
        case 2: z-=binary[i]; break;
        case 3: z-=nr*(nb>0?binary[i]/nb:generic); break;
        case 4: z-=nr*generic; break;
        case 6: z=dose*(nr>0?z/nr:generic); break;
        case 7: z=dose*generic; break;
        case 8: z=integrated[i]; break;
        case 9: z-=nr*self; break;
        case 10: z=-dose*generic; break;
        case 11: z-=integrated[i]; break;
        case 12: z=dose*(nm>0?b.mean[i]/nm:(i==j)); break;
        case 13: z=norm(integrated)*generic; break;
        }
        delta[i]=z;
    }
}

static void gradient(Batch &batch,const W &w,int n,const float *x,int mode,int j,W &g,Removal &b,
                     float *delta,bool all,unsigned short *mask,float dose) {
    const int kind=(mode+1)/2;
    for(int offset=0;offset<n;offset+=16*B) {
        batch.inputs(x+offset,n,mode||all);
        batch.forward(w);
        batch.backward(w,g);
        if(mode||all) batch.credit(w,j,(float*)&b,kind,mask+offset/16,kind==8||kind==11||kind==13||all);
    }
    for(int i=0;i<P;++i) ((float*)&g)[i]/=n;
    if(mode||all) {
        for(int i=0;i<K*D;++i) ((float*)&b)[i]/=n;
        modify(mode,j,w,b,dose,delta);
        for(int i=0;i<D;++i) g.r[j][i]+=delta[i];
    }
}

static void adam(int t,int block,Learner &s,const W &grad) {
    auto w=(float*)&s.w, m=(float*)&s.m, v=(float*)&s.v;
    auto g=(const float*)&grad;
    float lr=0;
    for(int k=t;k<t+block;++k)
        lr+=.01*std::min(k/16384.,1.)*std::max(std::pow(.01,2.*k/1048576.),.01);
    float eta=lr/(1.-std::pow(.9,t+block));
    float b=1-std::pow(.9,block), c=1-std::pow(.999,block);
    float scale=1./std::sqrt(1.-std::pow(.999,t+block));
    for(int i=0;i<P;++i) {
        m[i]+=b*(g[i]-m[i]);
        v[i]=(1-c)*v[i]+c*g[i]*g[i];
        w[i]=(1-.001f*lr)*w[i]-eta*m[i]/(std::sqrt(v[i])*scale+1.e-8f);
    }
}

extern "C" void step(Learner *s,int t,int count,int block,int n,const float *x,int mode,int j,
                     float *trace,int details,unsigned short *mask,const float *dose) {
    Batch batch;
    for(int k=0;k<count;++k) {
        W g={};
        Removal b={};
        float delta[D]={};
        gradient(batch,s->w,n,x+k*n*N,mode,j,g,b,delta,details,mask+k*n/16,dose[k]);
        if(details) {
            std::copy_n((float*)&g,P,trace);
            std::copy_n((float*)&b,K*D,trace+P);
            std::copy_n(delta,D,trace+P+K*D);
            trace+=P+(K+1)*D;
        }
        adam(t+k*block,block,*s,g);
    }
}
