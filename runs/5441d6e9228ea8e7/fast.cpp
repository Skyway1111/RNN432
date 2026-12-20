// Hybrid schedules and estimand from az/estimators/hybrid.py. AVX-512.
#include "flow_kernel.h"
#include <chrono>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using I = __m512i;
inline V load(const float *v) { return _mm512_loadu_ps(v); }
inline unsigned pop(unsigned &bits) {
    unsigned j = __builtin_ctz(bits);
    bits &= bits - 1;
    return j;
}

// Evaluate 16 simultaneous histories until the varying slot.
struct Net {
    alignas(64) float a[16], r[16][16], o[10][16], first[2][16]{};
    V col[2][16], stripe[2][16];
    explicit Net(const double *w, bool sweep) {
        for (int j=0; j<16; ++j) a[j]=w[j];
        for (int i=0; i<16; ++i) {
            for (int j=0; j<16; ++j) {
                r[i][j]=w[16+i*16+j];
                if (i<10) o[i][j]=w[272+i*16+j];
                first[a[j]>0][i]+=a[j]*r[i][j];
                if (sweep) {
                    col[0][j][i]=stripe[0][j^i][i]=r[i][j];
                    col[1][j][i]=stripe[1][j^i][i]=i<10 ? o[i][j] : 0.f;
                }
            }
        }
    }
    template<bool Final=false>
    __attribute__((noipa)) void step(const V *p, V x, V *q, I &active) const {
        V h[16];
        I count[4]{};
#pragma GCC unroll 16
        for (int i=0; i<16; i++) {
            V z=p[i]+a[i]*x;
            h[i]=relu(z);
            count[i%4]=_mm512_mask_add_epi32(count[i%4],_mm512_cmp_ps_mask(z,V{},_CMP_GT_OQ),
                                              count[i%4],_mm512_set1_epi32(1));
        }
        active=_mm512_add_epi32(active,_mm512_add_epi32(_mm512_add_epi32(count[0],count[1]),
                                                        _mm512_add_epi32(count[2],count[3])));
        constexpr int tile=Final ? 10 : 8;
        for (int b=0; b<(Final ? 10 : 16); b+=tile) {
            V y[tile]{};
#pragma GCC unroll 16
            for (int i=0; i<16; ++i)
#pragma GCC unroll 10
                for (int j=0; j<tile; ++j)
                    y[j]+=h[i]*(Final ? o[b+j][i] : r[b+j][i]);
#pragma GCC unroll 10
            for (int j=0;j<tile;++j) q[b+j]=y[j];
        }
    }
    void prefix(const float *x, int k, V *out, I &paid) const {
        V h[2][16];
        V x0=load(x);
        for (int j=0;j<16;j++) h[0][j]=x0*(x0>0 ? V{}+first[1][j] : V{}+first[0][j]);
        I count{};
        for (int t=1;t<k-1;t++) step(h[(t-1)&1],load(x+16*t),h[t&1],count);
        step(h[k&1],load(x+16*(k-1)),out,count);
        paid=_mm512_add_epi32(_mm512_slli_epi32(count,4),_mm512_set1_epi32(17+32*(k-1)));
    }
    V points(const float *x, const V *pre, int k, int n, I &paid) const {
        V hit{};
        I count{}, last{};
        const float *p=x+160;
        for (int j=0;j<n;j++,p+=48) {
            V h[2][16],scores[10];
            const V *prev=pre;
            for (int t=k;t<9;t++) {
                step(prev,load(t==k?p:x+t*16),h[t&1],count);
                prev=h[t&1];
            }
            step<true>(prev,load(k==9?p:x+144),scores,last);
            V best=scores[0], ans{};
            for (int i=1;i<10;i++) {
                ans=scores[i]>best ? V{}+float(i) : ans;
                best=_mm512_max_ps(best,scores[i]);
            }
            hit+=ans==load(p+16) ? load(p+32) : V{};
        }
        paid=_mm512_add_epi32(paid,_mm512_slli_epi32(count,4));
        paid=_mm512_add_epi32(paid,_mm512_mullo_epi32(last,_mm512_set1_epi32(10)));
        paid=_mm512_add_epi32(paid,_mm512_set1_epi32(n*(32*(10-k)+12)));
        return hit;
    }
};

// Sixth order Taylor polynomial of survival at multiples of 1/16.
struct Normal {
    double table[257][7];
    Normal() {
        for (int i=0;i<257;i++) {
            double x=(i-128)/16., *p=table[i];
            p[0]=.5*std::erfc(x*.7071067811865475244);
            p[1]=-.3989422804014327*std::exp(-.5*x*x);
            p[2]=-.5*x*p[1];
            for (int k=3;k<=6;k++) p[k]=(-x*p[k-1]-(k-2.)/(k-1)*p[k-2])/k;
        }
    }
    double operator()(float x) const {
#ifdef EXACT_ERFC
        return .5*std::erfc(x*.7071067811865475244);
#endif
        int i=int(std::nearbyint(x*16.f));
        if (i < -128 || i > 128) return .5*std::erfc(x*.7071067811865475244);
        double d=x-i/16.;
        auto p=table[i+128];
        return p[0]+d*(p[1]+d*(p[2]+d*(p[3]+d*(p[4]+d*(p[5]+d*p[6])))));
    }
};
const Normal tail;
struct Knots {
    V jump[128];
    float x[128];
    int n;
};
// A row's active-column price defines the cut in the original history order.
// Physical SIMD work is counted separately, including padded lanes and speculation.
struct Sweep {
    const Net &net;
    float start;
    int price, extra=0, roots=0, pieces=0, arcs=0;
    double mass[3]{};
    template<bool Last>
    bool layer(V &z, V &v, const Knots &in, Knots &out, float next) {
        constexpr int R=Last ? 10 : 16;
        const V *m=net.stripe[Last], *col=net.col[Last];
        V c=z,d=v;
        unsigned mask=bits<_CMP_GT_OQ>(c) | (bits<_CMP_EQ_OQ>(c)&bits<_CMP_GT_OQ>(d));
        int active=__builtin_popcount(mask);
        price+=16+2*R*active;
        extra+=512-2*R*active;
        z=shuffled(m,relu(c),Last ? V{} : load(net.a)*next);
        v=shuffled(m,_mm512_maskz_mov_ps(mask,d),V{});
        int n=0;
        float lo=start;
        for (int i=0;i<=in.n;i++) {
            float hi=i==in.n ? 5.5f : in.x[i];
            V y=c+(hi-lo)*d;
            price+=33;
            unsigned cross=bits<_CMP_LT_OQ>(c*y);
            if (cross) {
                int count=__builtin_popcount(cross);
                if (n+count>128) return false;
                roots+=count;
                price+=(4+R)*count;
                extra+=(16-R)*count;
                int begin=n;
                do {
                    int h=pop(cross);
                    float point=std::clamp(lo-c[h]/d[h],lo,hi);
                    int j=n++;
                    while (j>begin && out.x[j-1]>point) {
                        price++;
                        out.x[j]=out.x[j-1];
                        out.jump[j]=out.jump[j-1];
                        --j;
                    }
                    out.x[j]=point;
                    out.jump[j]=std::abs(d[h])*col[h];
                } while(cross);
            }
            if (i==in.n) break;
            V jump=in.jump[i];
            price+=16;
            while (i+1<in.n && in.x[i+1]==hi) { jump+=in.jump[++i]; price+=16; }
            V delta=jump;
            if (bits<_CMP_EQ_OQ>(y)) delta=y==0 ? relu(d+jump)-negative(d) : jump;
            d+=jump;
            mask=~(bits<_CMP_LT_OQ>(y)|bits<_CMP_EQ_OQ>(delta))&65535u;
            active=__builtin_popcount(mask);
            price+=16+R*active;
            extra+=256-R*active;
            if (n==128) return false;
            out.x[n]=hi;
            out.jump[n++]=shuffled(m,_mm512_maskz_mov_ps(mask,delta),V{});
            c=y;
            lo=hi;
        }
        out.n=n;
        return true;
    }
    static unsigned losing(V z, int q) {
        V y=at(z,q);
        unsigned a=_mm512_cmp_ps_mask(z,y,_CMP_GT_OQ);
        unsigned b=_mm512_cmp_ps_mask(z,y,_CMP_EQ_OQ);
        return (a | (b & ((1u<<q)-1))) & 1023u;
    }
    double read(V z, V v, const Knots &in, int i, int j, int k, float xi, float xj) {
        float lo=start;
        int b=0;
        for (int a=0;a<3;a++) {
            int q=a==0 ? j : a==1 ? k : i;
            float end=a==0 ? xj : a==1 ? xi : 5.5f;
            float l=lo,r=lo;
            unsigned u=losing(z,q);
            auto add=[&]() {
                if (r>l) {
                    mass[a]+=tail(l)-tail(r);
                    price+=25;
                    arcs++;
                }
            };
            price+=10;
            while (lo<end) {
                pieces++;
                price+=27;
                float hi=b==in.n ? end : std::min(end,in.x[b]);
                V y=z+(hi-lo)*v;
                unsigned m=losing(y,q);
                if (!(u&m)) {
                    float left=lo,right=hi;
                    unsigned need=m|u;
                    if (need) {
                        price+=6*__builtin_popcount(need);
                        float zq=z[q],yq=y[q];
                        do {
                            int h=pop(need);
                            float f=z[h]-zq,g=y[h]-yq;
                            if (u&(1u<<h)) left=std::max(left,lo+(hi-lo)*f/(f-g));
                            else right=std::min(right,hi-(hi-lo)*g/(g-f));
                        } while(need);
                    }
                    if (left<right) {
                        if (r!=left) { add(); l=left; }
                        r=right;
                    }
                }
                if (b<in.n && hi==in.x[b]) {
                    v+=in.jump[b++];
                    price+=10;
                }
                z=y;
                u=m;
                lo=hi;
            }
            add();
        }
        price+=26;
        double f=1./(tail(start)-tail(5.5f));
        for (auto &a:mass) a*=f;
        return mass[0]+mass[1]+mass[2];
    }
};
struct Header { int rows,cap,setup,points; };
struct Weight { double mass, tilt; };
struct Row { double hit; int price; };
struct Totals { double estimate,paid,done,spent; };
struct Audit { double hit,price,dense,roots,pieces,arcs,mass[3]; };

template<bool Points>
bool run(const Net &net,const Header *g,Totals &z,Audit *audit,int stage) {
    const Weight *weights=reinterpret_cast<const Weight *>(g+1);
    const float *p=reinterpret_cast<const float *>(weights+g->rows);
    std::vector<Row> out(g->rows);
    Knots ev[2];
    for (int row=0;row<g->rows;) {
        int k=int(p[0]),count=int(p[1]),n=int(p[2]);
        p+=16;
        const float *ids=p,*x=p+16;
        p=x+16*(10+(Points ? 3*count : 2));
        row+=n;
        V pre[16];
        I paid;
        net.prefix(x,k,pre,paid);
        V hit{};
        if constexpr (Points) hit=net.points(x,pre,k,count,paid);
        alignas(64) int prices[16];
        _mm512_store_si512(prices,paid);
        if constexpr (Points) {
            int dense=17+288*(k-1)+count*(288*(9-k)+192+12);
            for (int a=0;a<n;a++) {
                int h=ids[a];
                out[h]={hit[a],prices[a]};
                if (audit) audit[h]={hit[a],double(out[h].price),double(dense)};
            }
        } else {
            const I column=_mm512_setr_epi32(0,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240);
            for (int a=0;a<n;a++) {
                int h=ids[a],i=x[160+a],j=x[176+a];
                float lo=x[16*k+a];
                Sweep s{net,lo,prices[a]+16,288*(k-1)+17-prices[a]};
                V v=load(net.a),c=_mm512_i32gather_ps(column,reinterpret_cast<float*>(pre)+a,4)+v*lo;
                ev[k&1].n=0;
                if (stage!=1) {
                    for (int t=k;t<9;t++) {
                        if (!s.layer<false>(c,v,ev[t&1],ev[1-(t&1)],x[16*(t+1)+a])) return false;
                        s.price+=16;
                    }
                    if (!s.layer<true>(c,v,ev[1],ev[0],0)) return false;
                }
                double hit=stage ? c[0]+v[0]+ev[stage==1?k&1:0].n
                                 : s.read(c,v,ev[0],i,j,k,x[16*i+a],x[16*j+a]);
                out[h]={hit,s.price};
                if (audit) audit[h]={hit,double(s.price),double(s.price+s.extra),
                                    double(s.roots),double(s.pieces),double(s.arcs),
                                    {s.mass[0],s.mass[1],s.mass[2]}};
            }
        }
    }
    int spent=g->setup,n=0;
    double err=0,mass=0;
    for (;n<g->rows && spent+out[n].price<=g->cap;n++) {
        spent+=out[n].price;
        err+=weights[n].mass*weights[n].tilt*(1.-out[n].hit);
        mass+=weights[n].mass;
    }
    z={1.-err/mass,double(n<g->rows?g->cap:spent),double(n),double(spent)};
    return n>0;
}
} // namespace

extern "C" long query(const double *w,const Header *points,const Header *lines,Totals *result,
                      Audit *p,Audit *q,int stage) {
    auto t=Clock::now();
    Net net(w,lines);
    if (points && !run<true>(net,points,result[0],p,0)) return -1;
    if (lines && !run<false>(net,lines,result[1],q,stage)) return -1;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}

// Pack once per layout. Rows of 16 in one arrival group have a common trial count.
extern "C" long pack(Header *g, int n, int cap, int setup, const double *x, const int *idx,
                     const double *weight, const double *tilt, const int *spec, const double *trial) {
    *g={n,cap,setup,spec!=nullptr};
    Weight *w=reinterpret_cast<Weight *>(g+1);
    float *buf=reinterpret_cast<float *>(w+n), *start[10]{};
    int rows[10]{}, count[10]{}, used[10]{};
    for (int h=0;h<n;h++) {
        int k=idx[3*h+2];
        if (k<2 || k>9) return -1;
        if (spec) {
            int c=spec[2*h];
            if (c<1 || c>9 || spec[2*h+1]!=k || (count[k] && count[k]!=c)) return -1;
            count[k]=c;
        }
        rows[k]++;
    }
    for (int k=2;k<=9;k++) {
        start[k]=buf;
        for (int j=0;j<rows[k];j+=16) {
            buf[0]=k;
            buf[1]=count[k];
            buf[2]=std::min(16,rows[k]-j);
            buf+=16*(12+(spec ? 3*count[k] : 2));
        }
    }
    for (int h=0;h<n;h++) {
        w[h]={weight[h],tilt[h]};
        int k=idx[3*h+2],j=used[k]++,c=spec ? 3*count[k] : 2;
        float *p=start[k]+(j/16)*16*(12+c)+16+j%16;
        *p=h;
        for (int a=0;a<10;a++) p[16*(a+1)]=x[10*h+a];
        if (spec) {
            for (int a=0;a<c;a++) p[16*(11+a)]=*trial++;
        } else {
            p[176]=idx[3*h];
            p[192]=idx[3*h+1];
        }
    }
    return buf-reinterpret_cast<float *>(g);
}
extern "C" long survival(const float *x, int n, double *z) {
    for (int j=0;j<n;j++) z[j]=tail(x[j]);
    return 0;
}
