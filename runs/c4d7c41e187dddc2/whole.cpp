// Separate exploratory solver. Increase the frozen kernel's factor capacity to 9 at build time.
#include "expanded.cpp"

// Three independent positive gap factors, then six independent lower values, given the fourth.
extern "C" void entire(const Weights *w,double u,const double *lower,const double *params,
                       double *out,double *work){
    constexpr int B=4;
    using E=Engine<B>;
    using S=State<B>;
    Context c{0,1,2,0,0,u};
    E e{*w,c,Unif,{}, {}, {},nullptr};
    e.laws[0].init(lower,e.cost);
    S input[3]{};
    input[0].mean()=u;
    for(int j=0;j<3;j++){
        if(j) input[j]=input[j-1];
        auto &law=e.laws[j+1];
        double mean=0;
        for(int k=0;k<B;k++){
            const double *p=params+4*(j*B+k);
            law.a[k].setup(p[0]+p[2],p[1]+p[2],e.cost);
            law.a[k].p=p[3];
            mean+=p[3]*(law.a[k].mu-p[2]);
        }
        input[j].mean()+=mean;
        for(int k=0;k<B;k++){
            int off=1+j*S::K+2*k;
            input[j].f[off]=law.a[k].mu-params[4*(j*B+k)+2]-mean;
            input[j].f[off+1]=law.a[k].sd;
        }
        e.cost.algebra+=12*B;
    }
    for(int m=0;m<T;m++) for(int s=0;s<T;s++) if(s!=m)
    for(int third=0;third<T;third++) if(third!=m && third!=s)
    for(int q=0;q<T;q++) if(q!=m && q!=s && q!=third) {
        E::Current v;
        v.n=3;
        for(int t=0;t<3;t++) v.law[t]=&e.laws[t+1];
        for(int t=0;t<T;t++){
            int pos=t==m?2:t==s?1:t==third?0:-1;
            bool novel=pos<0&&t!=q;
            if(novel) v.law[v.n]=&e.laws[0];
            S next[D]{};
            for(int i=0;i<D;i++){
                auto &z=next[i];
                if(t) for(int j=0;j<D;j++) z.add(w->r[i][j],v.h[j],v.n);
                if(pos>=0) z.add(w->a[i],input[pos],3);
                else if(t==q) z.mean()+=u*w->a[i];
                else z.inject(w->a[i],e.laws[0],v.n);
                z.rectify(v.law,v.n+novel,Unif,e.cost);
            }
            e.cost.mac+=(t?D*D*(1+S::K*v.n):0)+D*(novel?4*B+1:pos<0?1:1+S::K*3);
            e.cost.algebra+=12+D;
            v.n+=novel;
            std::copy_n(next,D,v.h);
        }
        *out++=e.win(v,s);
    }
    e.cost.emit(work);
}
