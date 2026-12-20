// Generalize the sparse tree in #2323. Carry separate lower functions in each arrival interval.
#include "shadow.cpp"

namespace {
template<int B> struct Branch {
    using E=Engine<B>;
    using H=Engine<B/2>;
    using Cur=typename E::Current;
    static constexpr int K=2*B;
    E e;
    H small;
    double *out;
    int parts,policy;
    Law<B> x[3][16];
    double px[3][16];
    int slot[10]{};

    void setup(const double *cuts) {
        e.init(cuts);
        cuts+=4*(B+1);
        for(int b=0;b<3;b++){
            double z=0;
            for(int a=0;a<parts;a++,cuts+=B+1){
                x[b][a].init(cuts,e.cost);
                px[b][a]=mass(cuts[0],cuts[B]);
                z+=px[b][a];
            }
            for(int a=0;a<parts;a++) px[b][a]/=z;
        }
        e.cost.algebra+=3*parts*(180*(B+1)+27);
    }

    Cur propagate(const Cur &v,int t){
        Cur next;
        next.n=v.n;
        for(int j=0;j<v.n;j++) next.law[j]=v.law[j];
        if(!t) return next;
        for(int l=0;l<D;l++){
            const auto &h=v.h[l];
            if(h.f[0]==0) continue;
            for(int m=0;m<=K*v.n;m++){
                if(h.f[m]==0.) continue;
                for(int i=0;i<D;i++) next.h[i].f[m]+=e.w.r[i][l]*h.f[m];
                e.cost.mac+=D;
            }
            e.cost.algebra+=1+K*v.n;
        }
        e.cost.algebra+=D;
        return next;
    }

    Cur inject(Cur v,const Law<B> *law,double fixed=0){
        if(law) v.law[v.n]=law;
        for(int i=0;i<D;i++){
            auto &z=v.h[i];
            if(!law) z.mean()+=e.w.a[i]*fixed;
            else z.inject(e.w.a[i],*law,v.n);
            z.rectify(v.law,v.n+bool(law),Unif,e.cost);
        }
        v.n+=bool(law);
        e.cost.mac+=D*(!law?1:4*B+1);
        e.cost.algebra+=12;
        return v;
    }

    struct Probe {
        // One pair per cell. At q behind X, each first piece visits all pending q before the second.
        Cur first[21];
        Charge ordinary{},collapsed{};
        double *ablation=nullptr,*hidden=nullptr;
        int key=0;
    };
    Probe *probe=nullptr;

    void observe(const Cur &v,int cell,int y,double weight) {
        auto &d=*probe;
        int b=cell%3;
        int col=0;
        while(v.law[col]!=&x[b][0] && (parts==1||v.law[col]!=&x[b][1])) col++;
        int part=v.law[col]==&x[b][1];
        if(d.hidden){
            int group=d.key?1+__builtin_ctz(d.key):0;
            auto ptr=d.hidden+((cell*7+group)*2+part)*D*(1+J*K);
            for(int i=0;i<D;i++)
                std::copy_n(v.h[i].f,1+J*K,ptr+i*(1+J*K));
        }
        if(!d.ablation) return;
        if(part==0) { d.first[cell]=v; return; }
        auto &u=d.first[cell];
        Cur z=v;
        // E[h|X] and every E[h|lower_j] survive this deletion within a sign group.
        for(int i=0;i<D;i++) for(int j=0;j<J;j++) if(j!=col)
            for(int k=1+j*K;k<=K*(j+1);k++)
                u.h[i].f[k]=z.h[i].f[k]=px[b][0]*u.h[i].f[k]+px[b][1]*z.h[i].f[k];
        Charge save=e.cost;
        e.cost=d.collapsed;
        d.ablation[cell]+=weight*(px[b][0]*e.win(u,y)+px[b][1]*e.win(z,y))/px[b][1];
        e.cost.algebra+=D*(J-1)*K*2+7;
        d.collapsed=e.cost;
        e.cost=save;
    }
    void walk(const Cur &v,int t,int index,int band,double weight=1.){
        const auto &c=e.c;
        if(t==T){
            Cur u=v;
            int y=band==0?c.j:band==1?c.k:c.i,cell=3*index+band;
            Charge before=e.cost;
            out[cell]+=weight*e.win(u,y);
            e.cost.algebra+=6;
            if(probe){
                probe->ordinary.mac+=e.cost.mac-before.mac;
                probe->ordinary.algebra+=e.cost.algebra-before.algebra;
                probe->ordinary.integrals+=e.cost.integrals-before.integrals;
                probe->ordinary.switches+=e.cost.switches-before.switches;
                observe(v,cell,y,weight);
            }
            return;
        }
        auto z=propagate(v,t);
        if(t==c.k){
            for(int b=0;b<3;b++) for(int a=0;a<parts;a++)
                walk(inject(z,&x[b][a]),t+1,index,b,weight*px[b][a]);
        } else if(t==c.i || t==c.j)
            walk(inject(z,nullptr,t==c.i?c.A:c.B),t+1,index,band,weight);
        else if(index<0){
            walk(inject(z,nullptr,c.U),t+1,slot[t],band,weight);
            if(slot[t]<6) walk(inject(z,&e.laws[0]),t+1,index,band,weight);
        } else walk(inject(z,&e.laws[0]),t+1,index,band,weight);
    }
    Law<B> conditioned[2]{};

    // Branch sign masks before the first fixed input. Delay recombination until
    // a second fixed input has replaced the early leaders, then recenter.
    void extend(Cur &joint, const Cur &v,int start,int mask,double weight,const double *ps){
        int n=v.n;
        joint.n=n;
        for(int i=0;i<D;i++) joint.h[i].mean()+=weight*v.h[i].f[0];
        for(int j=0;j<n;j++){
            bool split=j<start;
            int bit=mask>>j&1;
            joint.law[j]=&e.laws[0];
            double a=split?weight/ps[bit]:weight;
            for(int b=0;b<B;b++) if(!split || (b>=B/2)==bit){
                int k=1+K*j+2*b;
                for(int i=0;i<D;i++){
                    joint.h[i].f[k]+=a*(v.h[i].f[0]+v.h[i].f[k]);
                    joint.h[i].f[k+1]+=a*v.h[i].f[k+1];
                }
                e.cost.algebra+=3*D;
            }
        }
        e.cost.algebra+=D+n*5;
    }
    void postpone(const typename H::Current *states,int t,int q,const double *weights,const double *ps) {
        const auto &c=e.c;
        int first=std::min(c.i,c.j), other=std::max(c.i,c.j);
        int last=q<0?other:first;
        if(policy==2) last=std::min(last,t+1);
        Cur merged[11];
        for(int mask=0;mask<(1<<t);mask++){
            auto h=states[mask];
            small.advance(h,t,q,0,0.);
            auto z=expand(h,t,mask);
            for(int r=t+1;r<=last;r++){
                auto v=propagate(z,r);
                if(r==c.i || r==c.j){
                    z=inject(v,nullptr,r==c.i?c.A:c.B);
                } else if(q<0){
                    extend(merged[r],inject(v,nullptr,c.U),t,mask,weights[mask],ps);
                    if(slot[r]==6) break;
                    z=inject(v,&e.laws[0]);
                } else z=inject(v,&e.laws[0]);
                if(r==last) extend(merged[10],z,t,mask,weights[mask],ps);
            }
        }
        for(int r=t+1;r<=10;r++) if(merged[r].n){
            auto &v=merged[r];
            for(auto &h:v.h) for(int k=1;k<=v.n*K;k+=2) h.f[k]-=h.mean();
            e.cost.algebra+=B*D*v.n;
            walk(v,r==10?last+1:r+1,r==10?q:slot[r],-1);
        }
    }
    // Retain a selected subset of the signs through the readout.
    int keep(int mask,int t) {
        int all=(1<<t)-1, last=1<<(t-1);
        switch(policy){
            case 0: return 0;
            case 4: return 1;
            case 5: return last;
            case 6: return mask?2*(mask&-mask)-1:all;
            case 7: return mask?all&-(1<<(31-__builtin_clz(mask))):all;
            case 8: return last|1;
            case 9: return 3;
            case 10: return last|(last>>1);
            default: return all;
        }
    }

    Cur expand(const typename H::Current &h,int t,int mask) {
        Cur z;
        z.n=t;
        for(int i=0;i<D;i++) z.h[i].mean()=h.h[i].f[0];
        for(int j=0;j<t;j++){
            int bit=mask>>j&1;
            z.law[j]=&conditioned[bit];
            for(int i=0;i<D;i++){
                if constexpr(B==2) z.h[i].f[2+K*j+B*bit]=h.h[i].f[1+j];
                else std::copy_n(h.h[i].f+1+B*j,B,z.h[i].f+1+K*j+B*bit);
            }
        }
        return z;
    }

    void group(const typename H::Current *states,int t,int q,const double *weights,const double *ps){
        Cur joint[64];
        double masses[64]{};
        for(int m=0;m<(1<<t);m++){
            int fixed=keep(m,t), key=m&fixed;
            auto h=states[m];
            small.advance(h,t,q,0,0.);
            auto z=expand(h,t,m);
            if(fixed==(1<<t)-1){
                if(probe) probe->key=key;
                walk(z,t+1,q,-1,weights[m]);
                continue;
            }
            auto &v=joint[key];
            double w=weights[m];
            masses[key]+=w;
            v.n=t;
            for(int i=0;i<D;i++) v.h[i].mean()+=w*z.h[i].mean();
            for(int j=0;j<t;j++){
                int bit=m>>j&1;
                bool restricted=fixed>>j&1;
                v.law[j]=restricted?&conditioned[bit]:&e.laws[0];
                double a=restricted?w:w/ps[bit];
                for(int k=1+K*j+B*bit;k<1+K*j+B*(1+bit);k+=2){
                    for(int i=0;i<D;i++){
                        v.h[i].f[k]+=a*(z.h[i].mean()+z.h[i].f[k]);
                        v.h[i].f[k+1]+=a*z.h[i].f[k+1];
                    }
                }
            }
            e.cost.algebra+=D+t*(3*B/2*D+4)+8;
        }
        for(int m=0;m<(1<<t);m++) if(masses[m]>0){
            auto &v=joint[m];
            double a=1./masses[m];
            for(auto &h:v.h){
                if(a!=1.) for(int k=0;k<=K*t;k++) h.f[k]*=a;
                for(int k=1;k<=K*t;k+=2) h.f[k]-=h.mean();
            }
            e.cost.algebra+=D*t*B+(a!=1.?D*(K*t+1):0)+6;
            if(probe) probe->key=m;
            walk(v,t+1,q,-1,masses[m]);
        }
    }
    void solve(){
        const auto &c=e.c;
        int first=(int)std::min(c.i,c.j),ix=0;
        for(int t=0;t<T;t++) if(t!=c.i && t!=c.j && t!=c.k) slot[t]=ix++;
        double ps[2]={};
        for(int s=0;s<2;s++){
            auto &law=small.laws[s];
            for(int i=0;i<B/2;i++){
                law.a[i]=e.laws[0].a[B/2*s+i];
                ps[s]+=law.a[i].p;
            }
            for(auto &a:law.a) a.p/=ps[s];
            conditioned[s]=e.laws[0];
            for(int i=0;i<B;i++) conditioned[s].a[i].p=(i>=B/2)==s?e.laws[0].a[i].p/ps[s]:0.;
        }
        typename H::Current states[64];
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
                if(policy==1||policy==2) postpone(states,t,q,weights,ps);
                else group(states,t,q,weights,ps);
                continue;
            }
            if(probe) probe->key=0;
            walk(joint,t+1,q,-1);
        }
        e.cost.mac+=small.cost.mac;
        e.cost.algebra+=small.cost.algebra+1024;
        e.cost.integrals+=small.cost.integrals;
        e.cost.switches+=small.cost.switches;
    }
};
}

namespace {
template<int B>
void run(const Weights &w,int n,const Context *c,const double *cuts,int parts,int policy,double *p,double *cost){
    for(int i=0;i<n;i++){
        Branch<B> z{{w,c[i],Unif,{},{},{},nullptr},{w,c[i],Unif,{},{},{},nullptr},
                    p+21*i,parts,policy,{},{},{},{}};
        z.setup(cuts+i*(4+3*parts)*(B+1));
        z.solve();
        z.e.cost.emit(cost+4*i);
    }
}
}
extern "C" void pair(const Weights *w,int n,const Context *c,const double *cuts,int bins,int parts,int policy,
                     double *p,double *cost){
    auto f=bins==2?run<2>:bins==4?run<4>:bins==6?run<6>:bins==8?run<8>:run<10>;
    f(*w,n,c,cuts,parts,policy,p,cost);
}

extern "C" void inspect_pair(const Weights *w,int n,const Context *c,const double *cuts,int parts,int policy,
                             double *p,double *cost,double *ablate,double *alternate,double *hidden){
    for(int i=0;i<n;i++){
        Branch<4> z{{*w,c[i],Unif,{},{},{},nullptr},{*w,c[i],Unif,{},{},{},nullptr},
                    p+21*i,parts,policy,{},{},{},{}};
        Branch<4>::Probe d;
        z.probe=&d;
        d.ablation=ablate?ablate+21*i:nullptr;
        d.hidden=hidden;
        z.setup(cuts+i*(4+3*parts)*5);
        z.solve();
        z.e.cost.emit(cost+4*i);
        if(alternate){
            auto &a=z.e.cost;
            Charge b{a.mac+d.collapsed.mac-d.ordinary.mac,a.algebra+d.collapsed.algebra-d.ordinary.algebra,
                     a.integrals+d.collapsed.integrals-d.ordinary.integrals,
                     a.switches+d.collapsed.switches-d.ordinary.switches};
            b.emit(alternate+4*i);
        }
    }
}
