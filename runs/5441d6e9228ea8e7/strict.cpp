// Separate sensitivity: charge the full dense matrices actually issued.
// Keep the full planned grid cost even when stopping earlier.
#include "fast.cpp"

namespace {
struct Input {
    V pre;
    const float *x;
    int k;
};

bool capped(const Net &net, const Header *g, double *z) {
    auto *weights=reinterpret_cast<const Weight *>(g+1);
    auto *p=reinterpret_cast<const float *>(weights+g->rows);
    std::vector<Input> states(g->rows);
    int spent=g->setup;
    for (int row=0;row<g->rows;) {
        const int k=p[0],n=p[2];
        const float *id=p+16,*x=p+32;
        spent+=16*(17+288*(k-1));
        if (spent>g->cap) return false;
        V pre[16];
        I unused;
        net.prefix(x,k,pre,unused);
        const I col=_mm512_setr_epi32(0,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240);
        for (int j=0;j<n;j++)
            states[int(id[j])]={_mm512_i32gather_ps(col,reinterpret_cast<float *>(pre)+j,4),x+j,k};
        row+=n;
        p+=14*16;
    }
    z[4]=spent;
    double mass=0,err=0;
    Knots ev[2];
    int n=0;
    for (;n<g->rows;n++) {
        const auto &a=states[n];
        const float *x=a.x;
        int k=a.k,i=x[160],j=x[176];
        if (spent+16>g->cap) break;
        Sweep s{net,x[16*k],16};
        V v=load(net.a),c=a.pre+v*s.start;
        ev[k&1].n=0;
        bool cut=false;
        for (int t=k;t<10;t++) {
            const Knots &in=ev[t&1];
            Knots &out=ev[1-(t&1)];
            // At most 16 new zeros per segment and 15 insertion comparisons per zero.
            int m=in.n;
            int upper=528+33*(m+1)+288*m+35*std::min(128,16*(m+1))+(t<9?16:0);
            if (spent+s.price+s.extra+upper>g->cap) {cut=true;break;}
            int start=s.price+s.extra;
            bool ok=t==9 ? s.layer<true>(c,v,in,out,0) : s.layer<false>(c,v,in,out,x[16*(t+1)]);
            if (t<9) s.price+=16;
            if (!ok || s.price+s.extra-start>upper) return false;
        }
        if (cut) {
            spent+=s.price+s.extra;
            break;
        }
        int m=ev[0].n;
        // Each piece clips against at most nine rivals and can add at most one arc.
        int upper=56+(27+6*9+25)*(m+3)+10*m;
        if (spent+s.price+s.extra+upper>g->cap) {
            spent+=s.price+s.extra;
            break;
        }
        int start=s.price;
        double hit=s.read(c,v,ev[0],i,j,k,x[16*i],x[16*j]);
        if (s.price-start>upper) return false;
        spent+=s.price+s.extra;
        double u=weights[n].mass;
        err+=u*weights[n].tilt*(1.-hit);
        mass+=u;
    }
    z[0]=1-err/mass;
    z[1]=n==g->rows ? spent : g->cap;
    z[2]=n;
    z[3]=spent;
    return n && spent<=g->cap;
}
} // namespace

extern "C" long strict(const double *w,const Header *p,const Header *l,int cost,double *z) {
    auto t=Clock::now();
    Net net(w,l);
    Totals result;
    if (cost>p->cap || !run<true>(net,p,result,nullptr,0) || result.done!=p->rows) return -1;
    z[0]=result.estimate;
    z[1]=p->cap;
    z[2]=result.done;
    z[3]=cost;
    z[4]=p->setup;
    if (l && !capped(net,l,z+5)) return -1;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
