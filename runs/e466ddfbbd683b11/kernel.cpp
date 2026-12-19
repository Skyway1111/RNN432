// CPU minibatches. Sixteen independent examples per lane group, FP32.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512;
extern "C" V _ZGVeN16v_expf(V);  // glibc libmvec

static V read(const float *p) {return _mm512_loadu_ps(p);}
static V flag(V test) {return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(test, V{}, _CMP_GT_OQ), _mm512_set1_ps(1));}
static V hot(V y, int j) {return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(y, _mm512_set1_ps(j), _CMP_EQ_OQ), _mm512_set1_ps(1));}

extern "C" void label(int n, int teacher, float *x) {
    // Shape per batch (5,n): three inputs then own and partner label.
    for (int i=0; i<n; i+=16) {
        V a=read(x+i), b=read(x+n+i), c=read(x+2*n+i);
        V u=_mm512_abs_ps(a), v=_mm512_abs_ps(b), w=_mm512_abs_ps(c);
        V p=(u>=v) ? ((u>=w) ? V{} : _mm512_set1_ps(2))
                    : ((v>=w) ? _mm512_set1_ps(1) : _mm512_set1_ps(2));
        V r=(u<v) ? ((u<w) ? V{} : _mm512_set1_ps(2))
                   : ((v<w) ? _mm512_set1_ps(1) : _mm512_set1_ps(2));
        V q=3.f-p-r;
        V f=(flag(a)*2.f-1.f)*(flag(b)*2.f-1.f)*(flag(c)*2.f-1.f);
        if (teacher==1) f=-f;                   // Q
        if (teacher==2) f=f*(((r==0.f) ? flag(a) : (r==1.f) ? flag(b) : flag(c))*2.f-1.f); // N
        _mm512_storeu_ps(x+3*n+i,(f>0.f) ? q : r);
        _mm512_storeu_ps(x+4*n+i,(f>0.f) ? r : q);
    }
}

// Descent, second moment of an iid batch, or terminal-only derivative of logit(own)-logit(partner).
enum Kind { Actual, Field, Late };
template<int D, Kind K>
static void grad(const float *w, const float *x, int n, float *g, float *v=nullptr) {
    constexpr int P=D*(D+4), O=D*(D+1);
    V sum[P]{}, sq[P]{};
    for (int m=0; m<n; m+=16) {
        auto input=[&](int j){return read(x+j*n+m);};
        auto add=[&](int j,V u) {
            sum[j]+=u;
            if constexpr(K==Field) sq[j]+=u*u;
        };
        V a=input(0), b=input(1), c=input(2), h[D], t[D], l[D], z[3]{};
        for (int i=0; i<D; ++i) h[i]=_mm512_max_ps(a*w[i],V{});
        auto recur=[&](V token, V *src, V *dst) {
            for (int i=0; i<D; ++i) {
                V u=token*w[i];
                for (int j=0; j<D; ++j) u+=w[D+i*D+j]*src[j];
                dst[i]=_mm512_max_ps(u,V{});
            }
        };
        recur(b,h,t);
        recur(c,t,l);
        if constexpr(K==Late) {
            for (int k=0; k<3; ++k) z[k]=hot(input(3),k)-hot(input(4),k);
        } else {
            for (int k=0; k<3; ++k)
                for (int j=0; j<D; ++j) z[k]+=l[j]*w[O+k*D+j];
            V mx=_mm512_max_ps(z[0],_mm512_max_ps(z[1],z[2]));
            for (V &q:z) q=_ZGVeN16v_expf(q-mx);
            V mass=z[0]+z[1]+z[2];
            for (int k=0; k<3; ++k) {
                z[k]=hot(input(3),k)-z[k]/mass;
                for (int j=0; j<D; ++j) add(O+k*D+j,z[k]*l[j]);
            }
        }
        V u[D], y[D]{}, r[D]{};
        for (int i=0; i<D; ++i) {
            u[i]=(w[O+i]*z[0]+w[O+D+i]*z[1]+w[O+2*D+i]*z[2])*flag(l[i]);
            if constexpr(K!=Late)
                for (int j=0; j<D; ++j) y[j]+=u[i]*w[D+i*D+j];
        }
        if constexpr(K!=Late) {
            for (int i=0; i<D; ++i) {
                y[i]*=flag(t[i]);
                for (int j=0; j<D; ++j) r[j]+=y[i]*w[D+i*D+j];
            }
        }
        for (int i=0; i<D; ++i) {
            if constexpr(K!=Late) add(i,r[i]*flag(h[i])*a+y[i]*b+u[i]*c);
            for (int j=0; j<D; ++j) add(D+i*D+j,u[i]*t[j]+y[i]*h[j]);
        }
    }
    for (int j=0; j<P; ++j) {
        g[j]=_mm512_reduce_add_ps(sum[j])/n;
        if constexpr(K==Field) {
            float mean2=g[j]*g[j];
            v[j]=mean2+(_mm512_reduce_add_ps(sq[j])/n-mean2)/1024.f;
        }
    }
}

#include "demand.hpp"

constexpr int DIAG=11;
template<int D>
static void move(float *step,const float *credit,const float *g,const float *total,
                 const float *mask,double dose,double *log) {
    double norm=0;
    for(int j=0;j<D*D;++j) norm+=double(step[D+j])*step[D+j];
    log[0]=std::sqrt(norm);
    if (dose==0) return;
    int ix[D*D], n=0;
    for (int i=0;i<D;++i) if (mask[i]) for(int j=0;j<D;++j) ix[n++]=D+i*D+j;

    double basis[3][D*D], u[D*D];
    auto dot=[&](const double *x, const double *y){
        double v=0;
        for (int i=0;i<n;++i) v+=x[i]*y[i];
        return v;
    };
    auto project=[&](double *x,int r){
        for (int j=0;j<r;++j) {
            double t=dot(x,basis[j]);
            for (int i=0;i<n;++i) x[i]-=t*basis[j][i];
        }
        return std::sqrt(dot(x,x));
    };
    const float *vec[]={step,g,total};
    int count=total ? 3 : 1;
    for (int j=0;j<count;++j) {
        for (int i=0;i<n;++i) basis[j][i]=vec[j][ix[i]];
        double q=project(basis[j],j);
        if (!j) log[3]=q;
        for (int i=0;i<n;++i) basis[j][i]=q>1e-15 ? basis[j][i]/q : 0.;
    }
    for (int i=0;i<n;++i) u[i]=credit[ix[i]];
    log[1]=std::sqrt(dot(u,u));
    double den=log[2]=project(u,count);
    if (den<1e-10) {
        log[4]=1;
        for (int j=0;j<n && den<1e-10;++j) {
            for (int i=0;i<n;++i) u[i]=(i==j);
            den=project(u,count);
        }
    }
    double gain=dose/den, a=0, b=0;
    for (int j=0;j<n;++j) {
        int i=ix[j];
        double before=step[i];
        step[i]+=float(gain*u[j]);
        double after=step[i], delta=after-before;
        log[5]+=delta*delta;
        log[6]+=after*after-before*before;
        log[7]+=delta*credit[i];
        log[8]+=delta*g[i];
        a+=double(g[i])*g[i];
        if (total) {
            log[9]+=delta*total[i];
            b+=double(total[i])*total[i];
        }
    }
    if (a>0) log[8]/=std::abs(dose)*std::sqrt(a);
    if (b>0) log[9]/=std::abs(dose)*std::sqrt(b);
    if (log[1]>0) log[10]=log[2]/log[1];
}

template<int D>
static void run(int begin,int steps,int block,int n,int refresh,int count,int target,
                float *state,const float *data,const double *schedule,
                const float *panel,const float *mask,const double *dose,double *log) {
    constexpr int P=D*(D+4);
    float *m=state+P, *v=m+P, step[P], g[P], b[P], d[P]{}, total[P]{};
    for (int j=0;j<steps;++j) {
        if (j%block==0) {
            const float *x=data+(j/block)*5*n;
            if (block==1 && n==1024) grad<D,Actual>(state,x,n,g);
            else grad<D,Field>(state,x,n,g,b);
        }
        if (refresh && j%refresh==0) {
            const float *p=panel+(j/refresh)*5*count;
            if (target>1) pressure<D,16>(state,p,count,total,d,target);
            else if (target==1) pressure<D>(state,p,count,total,d);
            else grad<D,Late>(state,p,count,d);
        }
        const double *rates=schedule+3*(begin+j);
        for (int i=0;i<P;++i) {
            m[i]+=0.1f*(g[i]-m[i]);
            v[i]=.999f*v[i]+.001f*(block==1 && n==1024 ? g[i]*g[i] : b[i]);
            step[i]=float(rates[1])*m[i]/(std::sqrt(v[i])*float(rates[2])+1e-8f)
                    -float(.001*rates[0])*state[i];
        }
        move<D>(step,d,g,target ? total : nullptr,mask,dose[j],log+DIAG*j);
        for (int i=0;i<P;++i) state[i]+=step[i];
    }
}

#define WIDTHS(X) X(4) X(6) X(8) X(10) X(12) X(16)
extern "C" void evolve(int width,int begin,int steps,int block,int n,int refresh,int count,int target,
                 float *state,const float *data,const double *schedule,
                 const float *panel,const float *mask,const double *dose,double *log) {
#define DO(d) if (width==d) return run<d>(begin,steps,block,n,refresh,count,target,state,data,schedule,panel,mask,dose,log);
    WIDTHS(DO)
#undef DO
}
extern "C" void derivative(int width,int n,const float *w,const float *x,float *g,float *v,float *d) {
#define DO(k) if (width==k) {grad<k,Field>(w,x,n,g,v); grad<k,Late>(w,x,n,d); return;}
    WIDTHS(DO)
#undef DO
}

extern "C" void bottleneck(int width,int n,const float *w,const float *x,float *t,float *m) {
#define DO(k) if (width==k) {pressure<k>(w,x,n,t,m); return;}
    WIDTHS(DO)
#undef DO
}

extern "C" void double_pressure(int width,int n,int mode,const float *w,const float *x,float *t,float *m) {
#define DO(k) if (width==k) {pressure<k,16>(w,x,n,t,m,mode); return;}
    WIDTHS(DO)
#undef DO
}
