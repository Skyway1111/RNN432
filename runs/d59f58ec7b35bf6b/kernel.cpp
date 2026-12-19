// Four signed prefixes repeated at each sign of the last input.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512d;
extern "C" V _ZGVeN8v_exp(V);
constexpr double L=5./9, H=8./9;
constexpr V zero{}, one{1,1,1,1,1,1,1,1}, s{-1,-1,1,1,-1,-1,1,1}, t{-1,1,-1,1,-1,1,-1,1},
            u{-1,-1,-1,-1,1,1,1,1};
static V pos(V v) {return _mm512_max_pd(v, zero);}
static V gate(V v) {return (v>zero) ? one : zero;}
static V read(const double *p) {return _mm512_loadu_pd(p);}
static double sum(V x) {return _mm512_reduce_add_pd(x);}

struct Prefix {
    V h[4], k[4], q[4];
    void make(const double *w, V x, V y, const double *late=nullptr) {
        if(!late) late=w+4;
        for(int i=0;i<4;++i) h[i]=pos(x*w[i]);
        for(int i=0;i<4;++i) {
            V z=y*w[i];
            for(int j=0;j<4;++j) z+=w[4+4*i+j]*h[j];
            k[i]=pos(z);
        }
        for(int i=0;i<4;++i) {
            q[i]=zero;
            for(int j=0;j<4;++j) q[i]+=late[4*i+j]*k[j];
        }
    }
    // bits i*4+p. For no band, report rows with a nonzero saturated sum.
    int detect(const double *w, int &outer) const {
        int bands=0;
        outer=0;
        for(int i=0;i<4;++i) {
            V a=_mm512_abs_pd(q[i]);
            int inside=_mm512_cmp_pd_mask(a,one*(L*std::abs(w[i])),_CMP_LT_OQ);
            int outside=_mm512_cmp_pd_mask(a,one*(H*std::abs(w[i])),_CMP_GT_OQ);
            int mask=(_mm512_cmp_pd_mask(q[i],zero,_CMP_GT_OQ)^6)&outside;
            bands|=(15&~(inside|outside))<<(4*i);
            if (2*__builtin_popcount(mask&15)!=__builtin_popcount(outside&15)) outer|=1<<i;
        }
        return bands;
    }
    void backward(const double *w, V z, V p0, V p1, V p2, V *g, V *dq,int part=0) const {
        V a[4], o[3]{};
        for(int i=0;i<4;++i) {
            a[i]=pos(q[i]+w[i]*z);
            for(int j=0;j<3;++j) o[j]+=a[i]*w[20+4*j+i];
        }
        V m=_mm512_max_pd(o[0],_mm512_max_pd(o[1],o[2]));
        for(auto &v:o) v=_ZGVeN8v_exp(v-m);
        V den=o[0]+o[1]+o[2];
        o[0]=p0-o[0]/den;
        o[1]=p1-o[1]/den;
        o[2]=p2-o[2]/den;
        if(part==4) o[0]=o[2]=-.5*o[1];
        if(part==5) {
            o[0]=.5*(o[0]-o[2]);
            o[1]=zero;
            o[2]=-o[0];
        }
        if(part==6) {
            o[0]=o[2]=one/6.;
            o[1]=-one/3.;
        }
        for(int i=0;i<4;++i) {
            V e{};
            for(int j=0;j<3;++j) {
                e+=w[20+4*j+i]*o[j];
                g[20+4*j+i]+=a[i]*o[j];
            }
            e*=gate(a[i]);
            g[i]+=z*e;
            dq[i]+=e;
        }
    }
    void pull(const double *w, V x, V y, V *g, V *dq, const double *late=nullptr, double *g2=nullptr) const {
        if(!late) late=w+4;
        V dk[4]{}, dh[4]{};
        for(int i=0;i<4;++i)
            for(int j=0;j<4;++j) dk[j]+=dq[i]*late[4*i+j];
        for(int i=0;i<4;++i) {
            dk[i]*=gate(k[i]);
            for(int j=0;j<4;++j) {
                dh[j]+=dk[i]*w[4+4*i+j];
                g[4+4*i+j]+=dq[i]*k[j]+dk[i]*h[j];
                if(g2) g2[4*i+j]=sum(dq[i]*k[j])/16.;
            }
        }
        for(int i=0;i<4;++i) g[i]+=x*gate(h[i])*dh[i]+y*dk[i];
    }
    void grad(const double *w, int target, double *out,const double *late=nullptr,double *g2=nullptr,
              double v=6./9,double low=L,double high=H) const {
        // 0 common CE, +1 P, −1 Q, 2 N, 3 continue common.
        V g[32]{}, dq[4]{}, y0, y1;
        if (target==2) {
            y0=s*t;
            y1=-t*u;
        } else {
            y0=s*t*u*double(target>=3?0:target);
            y1=-y0;
        }
        backward(w,u*low,(one+y0)*.5,zero,(one-y0)*.5,g,dq,target);
        backward(w,u*high,(one+y1)*.5,zero,(one-y1)*.5,g,dq,target);
        pull(w,s*v,t,g,dq,late,g2);
        for(int i=0;i<32;++i) out[i]=sum(g[i])/16.;
    }
};

extern "C" void gradient(int n,const double *w,int teacher,double *g,int *status) {
    for(int i=0;i<n;++i,w+=32,g+=32,status+=2) {
        Prefix p;
        p.make(w,s*(6./9),t);
        status[0]=p.detect(w,status[1]);
        p.grad(w,teacher,g);
    }
}

static double dot(const double *x,const double *y) {
    double z=0;
    for(int i=0;i<32;++i) z+=x[i]*y[i];
    return z;
}

static double normalize(double *x) {
    double n=std::sqrt(dot(x,x));
    for(int i=0;i<32;++i) x[i]/=std::max(n,1e-30);
    return n;
}
static void remove(double *x, const double *y) {
    double norm=dot(y,y);
    if(norm<1e-40) return;
    double scale=dot(x,y)/norm;
    for(int i=0;i<32;++i) x[i]-=scale*y[i];
}

// Project the fixed entrance normal off current descent and the AdamW movement.
static void edit(double *step, const double *g,const double *normal,double dose,double *audit) {
    double tangent[32], e[32];
    std::copy(g,g+32,tangent);
    remove(tangent,step);
    std::copy(normal,normal+32,e);
    for(int k=0;k<2;++k) {
        remove(e,step);
        remove(e,tangent);
    }
    if(normalize(e)<1e-12) {
        audit[0]++;
        for(int j=0;j<3;++j) {
            std::fill(e,e+32,0.);
            e[j]=1.;
            remove(e,step);
            remove(e,tangent);
            if(normalize(e)>1e-12) break;
        }
    }
    double nom=dot(step,step);
    audit[1]+=nom;
    audit[2]+=dose*dose;
    audit[3]=std::max(audit[3],std::abs(dot(e,g))/std::max(1e-30,std::sqrt(dot(g,g))));
    audit[4]=std::max(audit[4],std::abs(dot(e,step))/std::max(1e-30,std::sqrt(nom)));
    for(int i=0;i<32;++i) step[i]+=e[i]*dose;
    audit[5]=std::max(audit[5],std::abs(dot(step,step)-nom-dose*dose)/std::max(nom+dose*dose,1e-30));
}

static void adam(double *w, double *m, double *v, const double *g, const double *rate,
                 double *step,int n=32) {
    for(int i=0;i<n;++i) {
        m[i]+=.1*(g[i]-m[i]);
        v[i]=.999*v[i]+.001*g[i]*g[i];
        step[i]=rate[1]*m[i]/(std::sqrt(v[i])*rate[2]+1e-8)-.001*rate[0]*w[i];
    }
}

struct Event {
    double time, bands, outer, audit[6], w[32];
};

static void single(int begin,int end,int target,int block,int steer,double dose,
                   double *w,const double *rates,const double *normal,Event &event) {
    double *m=w+32,*v=w+64,step[32],g[32];
    bool found=event.time<=1024;
    for(int j=begin;j<=end;++j) {
        Prefix p;
        bool refresh=(j==begin || j%block==0);
        bool check=!found && j<=1024;
        if(check || refresh) p.make(w,s*(6./9),t);
        if(check) {
            int outer;
            int bands=p.detect(w,outer);
            if(bands || outer || j==1024 || j==end) {
                found=bands || outer;
                event.time=found?j:1025;
                event.bands=bands;
                event.outer=outer;
                std::copy(w,w+32,event.w);
                if(found && (target==0 || target>=4)) return;
            }
        }
        if(j==end) break;
        // On B the exact objective and derivative equal the half-mixture.
        if(refresh) {
            int outer;
            bool blind=std::abs(target)==1 && !p.detect(w,outer) && !outer;
            p.grad(w,blind || target==3 ? 0 : target,g);
        }
        const double *rate=rates+3*j;
        adam(w,m,v,g,rate,step);
        if(j<steer && dose!=0 && rate[0]) edit(step,g,normal,dose*rate[0],event.audit);
        for(int i=0;i<32;++i) w[i]+=step[i];
    }
}
extern "C" void run(int n,int begin,int end,int target,int block,int steer,double dose,
                    double *state,const double *rates,const double *normal,Event *events) {
    for(int i=0;i<n;++i) single(begin,end,target,block,steer,dose,
                                state+96*i,rates,normal+32*i,events[i]);
}

// Padded 24 entries for a,b,w,O in R=b w^T, or 8 for the odd paired family.
static void expand(const double *x,int mode,double *w,double *b,const double *&write) {
    if(mode==1) {
        std::copy(x,x+4,w);
        std::copy(x+4,x+8,b);
        write=x+8;
        std::copy(x+12,x+24,w+20);
    } else {
        write=x+2;
        for(int i=0;i<2;++i) {
            w[i]=1;
            w[3-i]=-1;
            b[i]=b[3-i]=x[i];
            w[20+i]=w[31-i]=x[6+i];
            w[28+i]=w[23-i]=-x[6+i];
            w[24+i]=w[27-i]=0.;
        }
    }
    for(int i=0;i<4;++i)
        for(int j=0;j<4;++j) w[4+4*i+j]=b[i]*write[j];
}

static void chain(const double *g,int mode,const double *b,const double *write,double *d) {
    double db[4]{}, dw[4]{};
    for(int i=0;i<4;++i) {
        for(int j=0;j<4;++j) {
            db[i]+=g[4+4*i+j]*write[j];
            dw[j]+=g[4+4*i+j]*b[i];
        }
    }
    if(mode==1) {
        std::copy(g,g+4,d);
        std::copy(db,db+4,d+4);
        std::copy(dw,dw+4,d+8);
        std::copy(g+20,g+32,d+12);
    } else {
        std::copy(dw,dw+4,d+2);
        for(int i=0;i<2;++i) {
            d[i]=db[i]+db[3-i];
            d[6+i]=g[20+i]-g[23-i]-g[28+i]+g[31-i];
        }
    }
}
extern "C" void factors(int n,int begin,int end,int target,int mode,
                        double *state,const double *rates,double *last) {
    int dim=mode==1 ? 24 : 8;
    for(int i=0;i<n;++i,state+=3*dim,last+=dim) {
        double w[32],b[4],g[32],step[24];
        const double *write;
        for(int j=begin;j<end;++j) {
            expand(state,mode,w,b,write);
            Prefix p;
            p.make(w,s*(6./9),t);
            int outer;
            bool blind=std::abs(target)==1 && !p.detect(w,outer) && !outer;
            p.grad(w,blind ? 0 : target,g);
            chain(g,mode,b,write,last);
            adam(state,state+dim,state+2*dim,last,rates+3*j,step,dim);
            for(int k=0;k<dim;++k) state[k]+=step[k];
        }
    }
}

// Coordinates x=(logit of rho/.9, I+,I-, B+,B-, c_long,c_short).
#include "scalar.hpp"

extern "C" void centered(int n,int begin,int end,int target,
                         double *state,const double *rates,const double *center,double *last) {
    for(int i=0;i<n;++i,state+=21,last+=7) {
        double step[7];
        for(int j=begin;j<end;++j) {
            scalar(state,center[i],target,last);
            adam(state,state+7,state+14,last,rates+3*j,step,7);
            for(int k=0;k<7;++k) state[k]+=step[k];
        }
    }
}

// R = b w^T + lambda D. Even b,w and a fixed unit odd-by-odd D.
// Keep the reflection symmetry exact by averaging shared gradients.
extern "C" void channel(int n,int begin,int end,int target,double *state,const double *D,const double *lastD,
                        const double *rates,double *last,const double *grid) {
    for(int i=0;i<n;++i,state+=75,D+=16,lastD+=16,last+=25,grid+=3) {
        double x[32],b[4],g[32],step[25],second[16],g2[16];
        const double *write;
        for(int j=begin;j<end;++j) {
            expand(state,1,x,b,write);
            for(int k=0;k<16;++k) {
                second[k]=x[4+k]+state[24]*lastD[k];
                x[4+k]+=state[24]*D[k];
            }
            Prefix p;
            p.make(x,s*grid[0],t,second);
            p.grad(x,target,g,second,g2,grid[0],grid[1],grid[2]);
            chain(g,1,b,write,last);
            last[24]=0.;
            for(int k=0;k<16;++k) last[24]+=g[4+k]*D[k]+g2[k]*(lastD[k]-D[k]);
            for(int k=0;k<2;++k) {
                last[k]=.5*(last[k]-last[3-k]);
                last[3-k]=-last[k];
                for(int p:{4,8,16}) last[p+k]=last[p+3-k]=.5*(last[p+k]+last[p+3-k]);
            }
            for(int k=0;k<4;++k) last[12+k]=last[23-k]=.5*(last[12+k]+last[23-k]);
            adam(state,state+25,state+50,last,rates+3*j,step,25);
            for(int k=0;k<25;++k) state[k]+=step[k];
        }
    }
}

static V label(V x,V y,V z,V phase,int teacher) {
    if(teacher==2) return gate(-(x-y)*(x-z));
    x=_mm512_abs_pd(x);
    y=_mm512_abs_pd(y);
    z=_mm512_abs_pd(z);
    V least=gate(_mm512_min_pd(y,z)-x), most=gate(x-_mm512_max_pd(y,z));
    return (phase*double(teacher)>zero) ? (one-least-most) : least;
}

static void batch(const double *w,const double *data,int teacher,double *out) {
    V g[32]{};
    for(int k=0;k<1024;k+=8) {
        V x=read(data+k), y=read(data+1024+k), z=read(data+2048+k);
        V parity=x*y*z;
        Prefix p;
        p.make(w,x,y);
        V dq[4]{};
        p.backward(w,z,label(x,y,z,parity,teacher),label(y,x,z,parity,teacher),label(z,x,y,parity,teacher),g,dq);
        p.pull(w,x,y,g,dq);
    }
    for(int i=0;i<32;++i) out[i]=sum(g[i])/1024.;
}
extern "C" void gaussian(int begin,int count,int teacher,double *w,
                         const double *data,const double *rates,double *g) {
    double step[32];
    for(int j=begin;j<begin+count;++j,data+=3072) {
        batch(w,data,teacher,g);
        adam(w,w+32,w+64,g,rates+3*j,step);
        for(int i=0;i<32;++i) w[i]+=step[i];
    }
}
