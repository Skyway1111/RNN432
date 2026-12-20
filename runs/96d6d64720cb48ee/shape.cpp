// #2323 hinge projection, retaining the full input response curves up to R h9.
#include "shadow.cpp"

namespace {
constexpr int B=4,K=2*B,F=J*K;
using E=Engine<B>;
using Cur=E::Current;
struct Node {double h,p,cuts[B+1];};
struct Last {double knots[3][2][B+1];};
struct Case {double A,Bb,T0,I,L,Q;};
struct Observable {double v[D],prob,offset;};
struct Meter {double total,prefix,project,last;};
double cost(Charge c){return c.mac+c.algebra+c.integrals;}

void reduce(Cur &z,const Weights &w,const Context &c,int width,Charge &charge){
    if(!width)return;
    int f=z.n*K;
    double scale[F],m[D][F]={},save[D][F]={};
    for(int a=0;a<f;++a)scale[a]=std::sqrt(z.law[a/K]->a[(a%K)/2].p);
    for(int i=0;i<D;++i)for(int a=0;a<f;++a)m[i][a]=scale[a]*z.h[i].f[a+1];
    charge.algebra+=f*(11+D);
    Observable v[D]={};int cnt=0;
    if(width<0){
        width=-width;
        for(int i=0;i<D;++i){
            v[i].v[i]=1;v[i].prob=1.;v[i].offset=w.a[i]*w.a[i];
            for(int j=0;j<D;++j)v[i].offset+=std::pow(w.r[i][j]*w.a[j],2);
        }
        cnt=D;charge.algebra+=2*D*D+4*D;
    }else{
        double sc[D];
        for(int i=0;i<D;++i){
            double mean=0,en=0;
            for(const auto &o:w.o)mean+=o[i]/T;
            for(const auto &o:w.o)en+=std::pow(o[i]-mean,2);
            double knot=w.a[i]?z.h[i].mean()/w.a[i]:40.;
            sc[i]=en*std::pow(phi(knot)*w.a[i],2);
        }
        for(int band=0;band<3;++band){
            double l=band==0?-9:band==1?c.B:c.A,r=band==0?c.B:band==1?c.A:9;
            int y=band==0?c.j:band==1?9:c.i;
            double p=mass(l,r),x=(phi(l)-phi(r))/p;
            double end[D],s[T]={};
            for(int i=0;i<D;++i)end[i]=std::max(0.,z.h[i].mean()+w.a[i]*x);
            for(int j=0;j<T;++j)for(int i=0;i<D;++i)s[j]+=w.o[j][i]*end[i];
            int first=-1;
            for(int k=0;k<2;++k){
                int j=-1;
                for(int a=0;a<T;++a)if(a!=y && a!=first && (j<0||s[a]>s[j]))j=a;
                first=j;
                auto &d=v[cnt++];
                d.prob=p;d.offset=std::pow(s[y]-s[j],2);
                for(int i=0;i<D;++i)d.v[i]=end[i]>0?w.o[y][i]-w.o[j][i]:0.;
            }
        }
        for(int k=0;k<2;++k){
            int i=std::max_element(sc,sc+D)-sc;sc[i]=-1;
            auto &d=v[cnt++];d.v[i]=1;d.offset=std::pow(.2*w.a[i],2);d.prob=.125;
        }
        charge.algebra+=D*(2*T+18)+3*(46+4*D+D*T+4*T)+2*D;
    }
    double norm[D];
    for(int step=0;step<width;++step){
        double best=1.e-12,u[F]={},lensq=0;
        for(int k=0;k<cnt;++k){
            auto &d=v[k];
            double b[F]={};
            for(int i=0;i<D;++i)if(d.v[i]!=0){
                for(int a=0;a<f;++a)b[a]+=d.v[i]*m[i][a];
                charge.mac+=f;
            }
            double e=0;
            for(int a=0;a<f;++a)e+=b[a]*b[a];
            if(!step)norm[k]=d.prob/std::max(1.e-25,e+d.offset);
            if(e*norm[k]>best){best=e*norm[k];std::copy_n(b,f,u);lensq=e;}
            charge.algebra+=D+f+5;
        }
        if(lensq==0)break;
        double inv=1/std::sqrt(lensq);
        for(int a=0;a<f;++a)u[a]*=inv;
        for(int i=0;i<D;++i){
            double s=0;
            for(int a=0;a<f;++a)s+=m[i][a]*u[a];
            for(int a=0;a<f;++a){
                double t=s*u[a];save[i][a]+=t;m[i][a]-=t;
            }
        }
        charge.mac+=3*D*f+f+11;
    }
    for(int i=0;i<D;++i)for(int a=0;a<f;++a)
        z.h[i].f[1+a]=scale[a]?save[i][a]/scale[a]:0;
    charge.algebra+=2*D*f;
}

void solve(const Weights &w,const Case &ctx,const Node *node,int m,const Last &u,
           int width,int split,double *out,Meter &meter){
    Context c{ctx.I,ctx.L,9,ctx.A,ctx.Bb,ctx.T0};
    E e{w,c,Unif,{},{},{},nullptr};
    Law<B> last[3][2];
    double part[3][2];
    for(int b=0;b<3;++b){
        double tot=0;
        for(int j=0;j<2;++j){
            const auto &x=u.knots[b][j];
            last[b][j].init(x,e.cost);
            part[b][j]=mass(x[0],x[B]);tot+=part[b][j];
        }
        for(double &a:part[b])a/=tot;
    }
    e.cost.algebra+=6*((B+1)*180+27);
    double proj=0,dec=0;
    for(int l=0;l<std::max(1,m);++l){
        auto &h=node[l];
        Law<B> low[3];low[0].init(h.cuts,e.cost);
        e.cost.algebra+=180*(B+2)+16;
        double frac[2]={};
        if(h.h>0){
            for(int k=0;k<B;++k)frac[k/(B/2)]+=low[0].a[k].p;
            for(int j=0;j<2;++j){
                low[1+j]=low[0];
                for(int k=0;k<B;++k)low[1+j].a[k].p=k/(B/2)==j?low[0].a[k].p/frac[j]:0;
            }
            e.cost.algebra+=B*5;
        }
        int d=0;
        for(int q=-1;q<9;++q){
            if((q<0)!=(m==0) || q==c.i || q==c.j || q==ctx.Q)continue;
            int early=std::min({int(c.i),int(c.j),int(ctx.Q),q<0?9:q});
            int count=h.h>0?std::min(early,split):0;
            for(int pattern=0;pattern<(1<<count);++pattern){
                Cur state={};double prob=h.p;
                for(int t=0;t<9;++t){
                    int group=0;
                    if(t<count){group=1+((pattern>>t)&1);prob*=frac[group-1];}
                    c.U=t==q?h.h:ctx.T0;
                    e.advance(state,t,(t==q || t==ctx.Q)?t:-1,0,0,&low[group]);
                }
                Cur z={};z.n=state.n;
                for(int i=0;i<z.n;++i)z.law[i]=state.law[i];
                for(int i=0;i<D;++i)for(int j=0;j<D;++j)
                    z.h[i].add(w.r[i][j],state.h[j],state.n);
                e.cost.mac+=D*D*(K*state.n+1);
                double before=cost(e.cost);
                reduce(z,w,c,width,e.cost);
                proj+=cost(e.cost)-before;
                before=cost(e.cost);
                for(int b=0;b<3;++b)for(int j=0;j<2;++j){
                    Cur a=z;a.law[z.n]=&last[b][j];++a.n;
                    for(int i=0;i<D;++i){
                        a.h[i].inject(w.a[i],last[b][j],z.n);
                        a.h[i].rectify(a.law,a.n,Unif,e.cost);
                    }
                    int y=b==0?c.j:b==1?9:c.i;
                    double p=e.win(a,y);
                    out[3*d+b]+=prob*part[b][j]*p;
                    e.cost.mac+=D*(4*B+1)+4;
                }
                dec+=cost(e.cost)-before;
                e.cost.algebra+=count*3+24;
            }
            ++d;
        }
    }
    if(!m)for(int j=1;j<6;++j)std::copy_n(out,3,out+3*j);
    double t=cost(e.cost);
    meter={t,t-proj-dec,proj,dec};
}
}
extern "C" void shaped(const Weights *w,int n,const Case *ctx,const Node *nodes,int m,const Last *x,
                        int rank,int signs,double *out,Meter *costs){
    for(int i=0;i<n;++i)solve(*w,ctx[i],nodes+i*std::max(1,m),m,x[i],rank,signs,out+i*18,costs[i]);
}
