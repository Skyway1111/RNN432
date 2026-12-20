// Evaluation-only interventions. Substitute the projected state, then use the original suffix.
#include "shadow.cpp"

namespace {
using E=Engine<4>;
constexpr int V=32;

void decisions(const Weights &w,const double seq[T][V],int start,double h[D][V],int *out) {
    alignas(64) double tmp[D][V],v[V],best[V];
    for(int t=start;t<T;t++){
        for(int i=0;i<D;i++){
            for(int j=0;j<V;j++) tmp[i][j]=w.a[i]*seq[t][j];
            for(int l=0;l<D;l++)
                for(int j=0;j<V;j++) tmp[i][j]+=h[l][j]*w.r[i][l];
        }
        for(int i=0;i<D;i++) for(int j=0;j<V;j++) h[i][j]=std::max(0.,tmp[i][j]);
    }
    for(int i=0;i<T;i++){
        std::fill_n(v,V,0.);
        for(int l=0;l<D;l++)
            for(int j=0;j<V;j++) v[j]+=w.o[i][l]*h[l][j];
        for(int j=0;j<V;j++) if(!i || v[j]>best[j]){
            best[j]=v[j];
            out[j]=i;
        }
    }
}

void probe(const Weights &w,const Context &c,const double *cuts,const double *&x,int rows,double *out){
    E e{w,c,Unif,{}, {}, {},nullptr};
    e.init(cuts);
    for(int q=0;q<T;q++){
        if(q==c.i || q==c.j || q==c.k) continue;
        int end=std::min({int(c.i),int(c.j),q});
        int times[]={end,int(c.k)-1,int(c.k),9,9};
        for(int band=0;band<3;band++,out+=17){
            int y=band==0?c.j:band==1?c.k:c.i;
            E::Current states[T];
            states[end]=e.prefix(end,q,1.,6);
            for(int t=end+1;t<T;t++){
                states[t]=states[t-1];
                e.advance(states[t],t,q,band,1.);
            }
            out[0]=e.win(states[T-1],y);
            for(int n=0;n<rows;n+=V,x+=V*J){
                alignas(64) double seq[T][V],h[D][V]{},basis[1+J*8][V]{};
                int slot=0,truth[V],forecast[V];
                for(int j=0;j<V;j++) basis[0][j]=1;
                for(int t=0;t<T;t++){
                    if(t==c.i || t==c.j || t==q){
                        std::fill_n(seq[t],V,t==c.i?c.A:t==c.j?c.B:c.U);
                        continue;
                    }
                    const auto &law=t==c.k?e.laws[band+1]:e.laws[0];
                    for(int j=0;j<V;j++){
                        double v=seq[t][j]=x[J*j+slot];
                        int a=0;
                        while(a<3 && v>=law.a[a].h) a++;
                        basis[1+8*slot+2*a][j]=1;
                        basis[2+8*slot+2*a][j]=(v-law.a[a].mu)/law.a[a].sd;
                    }
                    slot++;
                }
                decisions(w,seq,0,h,truth);
                for(int j=0;j<V;j++) out[1]+=truth[j]==y;
                for(int step=0;step<5;step++){
                    auto &s=states[times[step]];
                    int negative=0;
                    for(int i=0;i<D;i++){
                        std::fill_n(h[i],V,0.);
                        for(int r=0;r<=s.n*8;r++)
                            if(s.h[i].f[r]!=0.) for(int j=0;j<V;j++) h[i][j]+=s.h[i].f[r]*basis[r][j];
                        for(int j=0;j<V;j++){
                            negative+=h[i][j]<-1e-10;
                            if(step==4) h[i][j]=std::max(h[i][j],0.);
                        }
                    }
                    decisions(w,seq,times[step]+1,h,forecast);
                    for(int j=0;j<V;j++){
                        out[2+step]+=forecast[j]==y;
                        out[7+step]+=forecast[j]!=truth[j];
                    }
                    out[12+step]+=double(negative)/D;
                }
            }
            for(int k=1;k<17;k++) out[k]/=rows;
        }
    }
}
}

extern "C" void intervene(const Weights *w,int n,const Context *c,const double *cuts,
                          const double *x,int rows,double *out){
    for(int i=0;i<n;i++) probe(*w,c[i],cuts+20*i,x,rows,out+21*17*i);
}
