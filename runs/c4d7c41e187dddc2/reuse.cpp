// Reorganize the same projection into a prefix tree, sharing R h before branching.
// Sign-conditioned factors have only two live bins. The unconditional factors have four.
#include "shadow.cpp"

namespace {
using E=Engine<4>;
using H=Engine<2>;
using Cur=E::Current;
struct Reuse {
    E e;
    H small;
    double *out;
    bool compact;
    int slot[10]{};

    Cur propagate(const Cur &v,int t){
        Cur next;
        next.n=v.n;
        for(int j=0;j<v.n;j++) next.law[j]=v.law[j];
        if(!t) return next;
        // Drop the largest-mass bin intercept and recover it by centering.
        int omit[J];
        for(int j=0;j<v.n;j++){
            int id=0;
            for(int i=1;i<4;i++) if(v.law[j]->a[i].p>v.law[j]->a[id].p) id=i;
            omit[j]=1+8*j+2*id;
        }
        for(int l=0;l<D;l++){
            const auto &h=v.h[l];
            if(h.f[0]==0) continue;
            for(int m=0;m<=8*v.n;m++){
                if(compact && m && m==omit[(m-1)/8]) continue;
                if(h.f[m]==0.) continue;
                for(int i=0;i<D;i++) next.h[i].f[m]+=e.w.r[i][l]*h.f[m];
                e.cost.mac+=D;
            }
            e.cost.algebra+=1+8*v.n;
        }
        if(compact) for(int j=0;j<v.n;j++){
            int k=omit[j];
            double p=v.law[j]->a[(k-1)%8/2].p;
            for(int a=0;a<4;a++){
                int m=1+8*j+2*a;
                if(m==k) continue;
                double r=-v.law[j]->a[a].p/p;
                for(auto &z:next.h) z.f[k]+=r*z.f[m];
            }
            e.cost.algebra+=4+D*3;
        }
        e.cost.algebra+=D+v.n*4;
        return next;
    }

    Cur inject(Cur v,int law,double fixed=0){
        if(law>=0) v.law[v.n]=&e.laws[law];
        for(int i=0;i<D;i++){
            auto &z=v.h[i];
            if(law<0) z.mean()+=e.w.a[i]*fixed;
            else z.inject(e.w.a[i],*v.law[v.n],v.n);
            z.rectify(v.law,v.n+(law>=0),Unif,e.cost);
        }
        v.n+=law>=0;
        e.cost.mac+=D*(law<0?1:17);
        e.cost.algebra+=12;
        return v;
    }

    void walk(const Cur &v,int t,int index,int band){
        const auto &c=e.c;
        if(t==T){
            Cur u=v;
            out[3*index+band]=e.win(u,band==0?c.j:band==1?c.k:c.i);
            return;
        }
        auto z=propagate(v,t);
        if(t==c.k){
            for(int b=0;b<3;b++) walk(inject(z,b+1),t+1,index,b);
        } else if(t==c.i || t==c.j) walk(inject(z,-1,t==c.i?c.A:c.B),t+1,index,band);
        else if(index<0){
            walk(inject(z,-1,c.U),t+1,slot[t],band);
            if(slot[t]<6) walk(inject(z,0),t+1,index,band);
        } else walk(inject(z,0),t+1,index,band);
    }

    void solve(){
        const auto &c=e.c;
        int first=(int)std::min(c.i,c.j),ix=0;
        for(int t=0;t<T;t++) if(t!=c.i && t!=c.j && t!=c.k) slot[t]=ix++;
        double ps[2]={};
        for(int s=0;s<2;s++){
            auto &law=small.laws[s];
            for(int i=0;i<2;i++){
                law.a[i]=e.laws[0].a[2*s+i];
                ps[s]+=law.a[i].p;
            }
            for(auto &a:law.a) a.p/=ps[s];
        }
        H::Current states[64];
        double weights[64]={1};
        e.cost.algebra+=128;
        for(int t=0;t<=std::min(6,first);t++){
            int q=t==first?-1:t;
            Cur joint;
            if(t>0 && first>=2 && c.U>0){
                for(int i=(1<<t)-1;i>=0;i--){
                    int p=i&((1<<(t-1))-1),bit=i>>(t-1);
                    if(i!=p) states[i]=states[p];
                    weights[i]=weights[p]*ps[bit];
                    small.advance(states[i],t-1,-1,0,0.,&small.laws[bit]);
                    small.cost.algebra+=4;
                }
            }
            if(t<2 || c.U<=0) joint=e.prefix(t,q,0,0);
            else {
                joint.n=t;
                for(int j=0;j<t;j++) joint.law[j]=&e.laws[0];
                for(int mask=0;mask<(1<<t);mask++){
                    H::Current v=states[mask];
                    small.advance(v,t,q,0,0.);
                    double w=weights[mask];
                    for(int i=0;i<D;i++) joint.h[i].mean()+=w*v.h[i].mean();
                    for(int j=0;j<t;j++){
                        int bit=mask>>j&1;
                        double a=w/ps[bit];
                        for(int b=0;b<2;b++){
                            int k=1+8*j+4*bit+2*b,l=1+4*j+2*b;
                            for(int i=0;i<D;i++){
                                joint.h[i].f[k]+=a*(v.h[i].mean()+v.h[i].f[l]);
                                joint.h[i].f[k+1]+=a*v.h[i].f[l+1];
                            }
                        }
                    }
                    e.cost.algebra+=D+t*(6*D+4);
                }
                for(auto &h:joint.h) for(int k=1;k<=t*8;k+=2) h.f[k]-=h.mean();
                e.cost.algebra+=4*D*t;
            }
            walk(joint,t+1,q,-1);
        }
        e.cost.mac+=small.cost.mac;
        e.cost.algebra+=small.cost.algebra+1024;
        e.cost.integrals+=small.cost.integrals;
        e.cost.switches+=small.cost.switches;
    }
};
}

extern "C" void reuse(const Weights *w,int n,const Context *c,const double *cuts,int compact,
                      double *p,double *cost){
    for(int i=0;i<n;i++){
        Reuse z{{*w,c[i],Unif,{},{},{},nullptr},{*w,c[i],Unif,{},{},{},nullptr},p+21*i,bool(compact)};
        z.e.init(cuts+20*i);
        z.solve();
        z.e.cost.emit(cost+4*i);
    }
}
