// All rival margins on the line through the latest of the top three positions.
#include "line.h"
#include "spin.h"
namespace {
constexpr int setup=8192, geometry=650, dot=256+48, limit=256;
struct Normal {
    struct Cell { double q,p; } cell[257];
    Normal(){
        for(int i=0;i<=256;i++){
            double x=(i-128)/16.;
            cell[i]={.5*std::erfc(.7071067811865475*x),.3989422804014327*std::exp(-.5*x*x)};
        }
    }
    double operator()(float t)const {
        int i=_mm_cvtss_si32(_mm_set_ss(t*16.f));
        double x=i/16., z=t-x;
        auto& a=cell[128+i];
        return a.q-a.p*z*(1+z*(-x*.5+z*((x*x-1.)/6.+z*x*(3.-x*x)/24.)));
    }
};
const Normal tail;
struct Knots {
    V jump[limit];
    float x[limit];
    int n;
};
struct Row {
    float x[10],a,b,k,high,scale,w[3],prob[3];
};
struct Weights : Model {
    V col[2][16];
    explicit Weights(const double *w):Model(w) {
        for(int j=0;j<16;j++)for(int i=0;i<16;i++){
            col[0][j][i]=w[16+16*i+j];
            col[1][j][i]=i<10?w[272+16*i+j]:0;
        }
    }
};
enum Kind { Full, Three, Frozen, Once };
struct Stats {
    int paid,done,roots,pieces,arcs,skipped,stops;
};
inline int pop(unsigned& q){int j=__builtin_ctz(q);q&=q-1;return j;}
inline V right(V z,V v){
    return _mm512_maskz_mov_ps(bits<_CMP_GT_OQ>(z)|(bits<_CMP_EQ_OQ>(z)&bits<_CMP_GT_OQ>(v)),v);
}
template<bool detail,Kind kind>
struct Solve {
    const Weights& w;
    const Row &r;
    Stats &s;
    int cap;
    int active(V z,bool last)const {
        return 256-(last?10:16)*__builtin_popcount(bits<_CMP_NEQ_OQ>(z));
    }
    bool layer(V &c,V &d,const Knots& in,Knots &out,int t)const {
        bool last=t==9;
        const V *M=last?w.o:w.r, *col=w.col[last];
        V z=c,v=d;
        s.paid+=2*dot+64;
        if constexpr(kind!=Frozen)s.paid+=50+in.n*(dot+98);
        if(s.paid>cap)return false;
        c=apply(M,relu(z),last?V{}:w.a*r.x[t+1]);
        V g=right(z,d);
        d=apply(M,g,V{});
        if constexpr(detail)s.skipped+=active(relu(z),last)+active(g,last);
        if constexpr(kind==Frozen){out.n=0;return true;}
        int n=0;
        float left=r.x[int(r.k)];
        for(int i=0;i<=in.n;i++){
            float end=i==in.n?r.high:in.x[i];
            V y=z+v*(end-left);
            unsigned mask=bits<_CMP_LT_OQ>(z*y);
            if(mask){
                int count=__builtin_popcount(mask);
                s.roots+=count;
                s.paid+=22*count;
                if(n+count>=limit || s.paid+count*(count-1)/2>cap)return false;
                int start=n;
                do{
                    int j=pop(mask);
                    float x=std::clamp(left-z[j]/v[j],left,end);
                    int p=n++;
                    while(p>start && out.x[p-1]>x){
                        out.x[p]=out.x[p-1];out.jump[p]=out.jump[p-1];--p;
                        ++s.paid;
                    }
                    out.x[p]=x;
                    out.jump[p]=col[j]*std::abs(v[j]);
                }while(mask);
            }
            if(i==in.n)break;
            V jump=in.jump[i];
            while(i+1<in.n && in.x[i+1]==end)jump+=in.jump[++i];
            V post=gate(y,jump);
            unsigned ties=bits<_CMP_EQ_OQ>(y);
            if(ties)post=_mm512_mask_mov_ps(post,ties,relu(v+jump)-negative(v));
            v+=jump;
            if(n>=limit)return false;
            out.x[n]=end;
            out.jump[n++]=apply(M,post,V{});
            if constexpr(detail)s.skipped+=active(post,last);
            left=end;z=y;
        }
        out.n=n;
        return true;
    }
    bool read(V y,V v,const Knots &in,float *mass) const {
        // Two label boundaries add two pieces. Reserve every possible clipping and CDF.
        int count=3+in.n;
        if(s.paid+96+192*count>cap)return false;
        s.paid+=96+40*count+16*in.n;
        s.pieces+=count;
        float x=r.x[int(r.k)];
        int i=0;
        unsigned candidates=READ;
        if constexpr(kind==Three)candidates=(1u<<int(r.a))|(1u<<int(r.b))|(1u<<int(r.k));
        for(int a=0;a<3;a++){
            int q=a==0?r.b:a==1?r.k:r.a;
            float bound=a==0?r.x[int(r.b)]:a==1?r.x[int(r.a)]:r.high;
            float start=x,stop=x;
            double hit=0;
            unsigned u=ahead(y-at(y,q),q)&candidates;
            auto add=[&](){
                if(stop>start){
                    hit+=tail(start)-tail(stop);
                    s.paid+=42;
                    s.arcs++;
                }
            };
            while(x<bound){
                float end=i==in.n?bound:std::min(in.x[i],bound);
                V z=y+v*(end-x);
                unsigned b=ahead(z-at(z,q),q)&candidates;
                if(!(b&u)){
                    float l=x,h=end;
                    unsigned mask=u|b;
                    if(mask){
                        s.paid+=7*__builtin_popcount(mask);
                        float yq=y[q],zq=z[q];
                        do{
                            int j=pop(mask);
                            float a=y[j]-yq,den=a+(zq-z[j]);
                            float root=x+(end-x)*(a/den);
                            if(u&(1u<<j))l=std::max(l,root);else h=std::min(h,root);
                        }while(mask);
                    }
                    if(l<h){
                        if constexpr(kind==Once){
                            if(start==stop){start=l;stop=bound;}
                        }else{
                            if(l!=stop){add();start=l;}
                            stop=h;
                        }
                    }
                }
                x=end;y=z;u=b;
                if(i<in.n && x==in.x[i])v+=in.jump[i++];
            }
            add();
            mass[a]=std::clamp(float(hit*r.scale),0.f,r.prob[a]);
        }
        return true;
    }
    bool solve(Knots *b,float *mass) const {
        int k=int(r.k);
        s.paid+=48+(k-1)*(dot+32);
        if(s.paid>cap)return false;
        V z=w.start(r.x[0],r.x[1]);
        for(int t=2;t<=k;t++){
            if constexpr(detail)s.skipped+=active(relu(z),false);
            z=w.step(z,r.x[t]);
        }
        V v=w.a;
        b[k&1].n=0;
        for(int t=k;t<=9;t++)
            if(!layer(z,v,b[t&1],b[(t+1)&1],t))return false;
        return read(z,v,b[0],mass);
    }
};
template<bool detail,Kind kind>
double run(const double *v,const Row*grid,int n,int cap,Stats *stats,float*out){
    Weights w(v);
    Knots b[2];
    Stats s{setup+n*geometry,0,0,0,0,0,0};
    double num=0,den=0;
    for(int i=0;i<n;i++){
        float mass[3];
        auto &r=grid[i];
        if(!Solve<detail,kind>{w,r,s,cap}.solve(b,mass)){
            s.paid=cap;s.stops=1;break;
        }
        for(int j=0;j<3;j++){
            if constexpr(detail)if(out)out[3*i+j]=mass[j];
            num+=mass[j]*r.w[j];den+=r.prob[j]*r.w[j];
        }
        s.done++;
    }
    *stats=s;
    return den>0?num/den:.1;
}
}
extern "C" double solve(const double *v,const Row *g,int n,int cap,Stats *stats,float*mass,int kind){
    if(kind==Three)return run<true,Three>(v,g,n,cap,stats,mass);
    if(kind==Frozen)return run<true,Frozen>(v,g,n,cap,stats,mass);
    if(kind==Once)return run<true,Once>(v,g,n,cap,stats,mass);
    if(kind==-1)return run<false,Full>(v,g,n,cap,stats,mass);
    return run<true,Full>(v,g,n,cap,stats,mass);
}
