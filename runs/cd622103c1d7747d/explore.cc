// Exploratory crossing tests only.
#include "flow.cc"

namespace {
struct Settings {
    float knots[2][6]; // same number of knots per side
    float count, tied, follow, falling, split, skip, gain, decay, rule;
};
struct Point {
    V d;
    unsigned ahead;
    float t, sf;
    float norm() const {
        return maximum(d, READ) - minimum(d, READ);
    }
    float lead(int q) const {
        return -maximum(d, READ ^ (1u<<q)) / norm();
    }
};
struct Sweep {
    const Model &w;
    const Anchor &base;
    const Face &g;
    const Settings &s;
    int p,q,r,i,j;
    float a, amp, scale;
    int used=0;
    Point eval(float t) {
        ++used;
        float u = g.x[p] + (2*scale)*t, v = g.x[q] + scale*t;
        auto y = base.move(w,g,i,j,i==p?u:v,i==p?v:u);
        return point(y,t);
    }
    float sf(float t) const { return std::erfc(a + scale*(float)sqrt(2.5)*t)*amp; }
    Point point(V y,float t) const {
        auto d=y-at(y,q);
        return {d, ahead(d,q), t, t ? sf(t):1.f};
    }
    float chord(const Point &l, const Point &u, bool split) {
        unsigned x=l.ahead, y=u.ahead;
        if (x&y) return 0;
        if (!(x|y)) return l.sf-u.sf;
        V dd=l.d-u.d;
        V root=ratio((x|y)&bits<_CMP_NEQ_OQ>(dd),l.d,dd);
        float a=x ? maximum(root,x) : 0, b=y ? minimum(root,y) : 1;
        if (a >= b) return 0;
        float ta=l.t + (u.t-l.t)*a, tb=l.t+(u.t-l.t)*b;
        if (split) {
            float t = s.split < 0 ? .5f*(l.t+u.t) : (x?ta:tb);
            Point m=eval(t);
            float a=chord(l,m,false)+chord(m,u,false);
            if (!s.gain) return a;
            float b=chord(l,u,false);
            return std::clamp(a+s.gain*(a-b),0.f,l.sf-u.sf);
        }
        return (x?sf(ta):l.sf)-(y?sf(tb):u.sf);
    }
    float solve(float *record) {
        bool up=g.up;
        const float *k=s.knots[up];
        int n=s.count;
        auto l=point(base.y,0);
        int m=0;
        if (!l.ahead && s.skip>=0) {
            bool check=l.lead(q)<=s.tied*((!up && p<q)?.5f:1.f) || p==9;
            if (!check) {
                if (record) record[1]=1;
                return 1;
            }
            m=int(s.skip);
        }
        float v=0;
        for(;m<n;m++){
            auto u=eval(k[m]);
            bool split=s.split && m < std::abs(s.split);
            v+=chord(l,u,split);
            if (!u.ahead) {
                float lead=u.lead(q);
                bool danger=false;
                if (s.falling>0) {
                    float fac=s.falling/(u.t-l.t);
                    V end=u.d+fac*(u.d-l.d);
                    if (s.rule==0) danger=end[r]>0;
                    if (s.rule==1) danger=maximum(end,READ)>0;
                    if (s.rule==2) danger=end[r]>0 || end[p]>0;
                }
                float th=s.follow/(1.f+s.decay*(u.t-k[0]));
                if (m+1==n || ((lead>th) && !danger)) {
                    if (record) record[1]=m+2;
                    return v+u.sf;
                }
            }
            l=u;
        }
        if(record) record[1]=0;
        return v;
    }
};
}
extern "C" void explore(const double *W,const Face *f,const float *aux,int n,const Settings *settings,int ns,
                        double *stats, float *rays) {
    Model model(W);
    Anchor base;
    for(int h=0; h<n; h++){
        const auto &g=f[h];
        const auto *z=aux+4*h;
        base.reset(model,g);
        for(int b=0;b<2;b++){
            int q=b?g.b:g.a, p=g.up?(b?g.a:g.b):g.c, r=g.up?g.c:(b?g.a:g.b);
            int i=min(p,q),j=max(p,q);
            for(int k=0;k<ns;k++){
                auto *rec=rays ? rays+3*((2*h+b)*ns+k) : nullptr;
                Sweep sw{model,base,g,settings[k],p,q,r,i,j,z[0],z[1],z[2]};
                float mass=sw.solve(rec);
                if(rec) rec[0]=mass,rec[2]=sw.used;
                auto *out=stats+4*k;
                out[0]+=z[3]*(1-mass);out[1]+=z[3];out[2]+=sw.used;out[3]+=sw.used*charge(i);
            }
        }
    }
}
