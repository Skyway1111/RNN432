// Exploratory repricing. Generate the 240 placements together for one fixed A,B,U.
#include "pair.cpp"

namespace {
using B=Branch<4>;
using Cur4=B::Cur;
using Half=B::H::Current;
struct All {
    Context &c;
    B b;
    double *out;
    int lookup[10][10][10]{};
    double mass[2]{};

    // Coefficients on bins of zero conditional probability cannot affect later projections.
    void sparse(Cur4 &v){
        for(int j=0;j<v.n;j++) for(int bit=0;bit<2;bit++) if(v.law[j]==&b.conditioned[bit]){
            for(auto &h:v.h) std::fill_n(h.f+1+8*j+4*(1-bit),4,0.);
        }
        b.e.cost.algebra+=2*v.n+6;
    }

    double win(Cur4 &v,int target){
        using S=State<4>;
        S scores[T]{};
        auto &cost=b.e.cost;
        for(int j=0;j<D;j++){
            for(int k=0;k<=8*J;k++){
                double a=v.h[j].f[k];
                if(a==0.) continue;
                for(int i=0;i<T;i++) scores[i].f[k]+=b.e.w.o[i][j]*a;
                cost.mac+=T;
            }
        }
        cost.algebra+=D*(1+8*J)+48;
        int order[T];
        for(int i=0;i<T;i++) order[i]=i;
        std::sort(order,order+T,[&](int i,int j){return scores[i].mean()>scores[j].mean();});
        int h=order[0]==target;
        S rival=scores[order[h]];
        for(int i=h+1;i<T;i++) if(order[i]!=target){
            auto more=scores[order[i]];
            more.add(-1,rival,J);
            cost.mac+=1+8*J;
            if(more.rectify(v.law,J,Unif,cost)>0.){
                rival.add(1,more,J);
                cost.mac+=1+8*J;
            }
            cost.algebra++;
        }
        auto margin=scores[target];
        margin.add(-1,rival,J);
        cost.mac+=1+8*J;
        cost.algebra+=1+8*J;
        if(std::all_of(margin.f,margin.f+1+8*J,[](double x){return x==0.;}))
            return b.e.win(v,target);
        return margin.rectify(v.law,J,Unif,cost);
    }

    void suffix(Cur4 v,int t,int i,int j,int k,int q,int band,double p) {
        sparse(v);
        b.e.cost.algebra+=24;
        if(t==T){
            int row=lookup[i][j][k],col=q-(i<q)-(j<q)-(k<q);
            out[row*21+3*col+band]+=p*win(v,band==0?j:band==1?k:i);
            return;
        }
        auto z=b.propagate(v,t);
        if(i<0) suffix(b.inject(z,nullptr,c.A),t+1,t,j,k,q,band,p);
        if(j<0) suffix(b.inject(z,nullptr,c.B),t+1,i,t,k,q,band,p);
        if(q<0) suffix(b.inject(z,nullptr,c.U),t+1,i,j,k,t,band,p);
        if(i>=0 && j>=0 && k<0)
            for(int g=0;g<3;g++) for(int r=0;r<2;r++)
                suffix(b.inject(z,&b.x[g][r]),t+1,i,j,t,q,g,p*b.px[g][r]);
        if(z.n-(k>=0)<6) suffix(b.inject(z,&b.e.laws[0]),t+1,i,j,k,q,band,p);
    }

    void start(int t,int q,const Half *prev,const double *weights) {
        int i=c.i==t?t:-1, j=c.j==t?t:-1;
        if(t<2 || c.U<=0){
            suffix(b.e.prefix(t,q,0,0),t+1,i,j,-1,q,-1,1.);
            return;
        }
        Cur4 joined[7];
        double prob[7]{};
        for(int m=0;m<(1<<t);m++){
            auto h=prev[m];
            b.small.advance(h,t,q,0,0.);
            Cur4 z=b.expand(h,t,m);
            double w=weights[m];
            int known=m?1+__builtin_ctz(m):t;
            if(known==t){
                suffix(z,t+1,i,j,-1,q,-1,w);
                continue;
            }
            Cur4 &u=joined[known];
            u.n=t;
            prob[known]+=w;
            for(int l=0;l<D;l++) u.h[l].mean()+=w*z.h[l].mean();
            for(int d=0;d<t;d++){
                int bit=m>>d&1;
                u.law[d]=d<known?&b.conditioned[bit]:&b.e.laws[0];
                double a=d<known?w:w/mass[bit];
                for(int k=1+8*d+4*bit;k<5+8*d+4*bit;k+=2) for(int l=0;l<D;l++){
                    u.h[l].f[k]+=a*(z.h[l].mean()+z.h[l].f[k]);
                    u.h[l].f[k+1]+=a*z.h[l].f[k+1];
                }
            }
            b.e.cost.algebra+=D+t*(6*D+4)+8;
        }
        for(int k=1;k<t;k++){
            auto &u=joined[k];
            double a=1/prob[k];
            for(auto &h:u.h){
                for(int l=0;l<=8*t;l++) h.f[l]*=a;
                for(int l=1;l<=8*t;l+=2) h.f[l]-=h.mean();
            }
            b.e.cost.algebra+=D*(12*t+1)+6;
            suffix(u,t+1,i,j,-1,q,-1,prob[k]);
        }
    }

    void solve(const double *cuts){
        b.setup(cuts);
        int row=0;
        for(int i=0;i<10;i++) for(int j=0;j<10;j++) if(i!=j)
            for(int k=std::max(i,j)+1;k<10;k++) lookup[i][j][k]=row++;
        b.e.cost.algebra+=4096+row*64;
        for(int s=0;s<2;s++){
            auto &small=b.small.laws[s];
            b.conditioned[s]=b.e.laws[0];
            for(int r=0;r<2;r++){
                small.a[r]=b.e.laws[0].a[2*s+r];
                mass[s]+=small.a[r].p;
            }
            for(auto &bin:small.a) bin.p/=mass[s];
            for(int r=0;r<4;r++) b.conditioned[s].a[r].p=(r/2==s?b.e.laws[0].a[r].p/mass[s]:0.);
        }
        Half prev[64];
        double w[64]={1.};
        for(int t=0;t<=6;t++){
            c.i=c.j=c.k=10;
            if(t && c.U>0) for(int m=(1<<t)-1;m>=0;m--){
                int p=m&((1<<(t-1))-1),s=m>>(t-1);
                if(p!=m) prev[m]=prev[p];
                w[m]=w[p]*mass[s];
                b.small.advance(prev[m],t-1,-1,0,0.,&b.small.laws[s]);
                b.small.cost.algebra+=4;
            }
            for(int who=0;who<3;who++){
                c.i=who==0?t:10;
                c.j=who==1?t:10;
                start(t,who==2?t:-1,prev,w);
            }
        }
        b.e.cost.mac+=b.small.cost.mac;
        b.e.cost.algebra+=b.small.cost.algebra;
        b.e.cost.integrals+=b.small.cost.integrals;
        b.e.cost.switches+=b.small.cost.switches;
    }
};
}

extern "C" void shared(const Weights *w,int n,const Context *cx,const double *z,double *p,double *cost){
    for(int i=0;i<n;i++){
        Context c=cx[i];
        All a{c,{{*w,c,Unif,{},{},{},nullptr},{*w,c,Unif,{},{},{},nullptr},nullptr,2,6,{},{},{},{}},p+5040*i};
        a.solve(z+50*i);
        a.b.e.cost.emit(cost+4*i);
    }
}
