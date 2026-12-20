// Analytic propagation for one context. No sampled lower values or hit counts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using namespace std;

extern "C" void dsyev_(const char*,const char*,int*,double*,int*,double*,double*,int*,int*);
namespace {
constexpr int D=16,N=10,P=9,L=8,K=12;
using V=double[D];
using M=double[D][D];
struct State { V m; M c; };
struct W { V a; M r; double o[N][D]; };
struct Context { double top[3], slot[3]; };
struct Bin { double p,m,v; };
struct Node { double p, cap; Bin bins[L]; };
struct Options {
    int rank;       // 0 = full
    int ranker;     // 0 = adjoint, 1 = largest normalized variance, 2 = scaled PCA
    int split;      // keep the sign of free t=0 until readout
    int degree;     // 0 fixed mask, 1 linear regression, 2..K switches
    int simple;     // 0 immediate merge, 1 single Gaussian, 2 delay one gate
    int order;      // 0 all rivals, 1 strongest, 2 independent, 3 fixed rival
};
struct Cost {
    double setup=0, adjoint=0, rank=0, recurrent=0, gate=0, readout=0;
    double states=0, gaussians=0, branches=0, active=0;
};
constexpr double pi=.39894228040143267794;
inline double Phi(double z){return .5*erfc(-.7071067811865475244*z);}
inline double phi(double z){return pi*exp(-.5*z*z);}
inline double sq(double v){return v*v;}
inline double dot(const V &a,const V &b) {
    double s=0;
    for(int i=0;i<D;++i)s+=a[i]*b[i];
    return s;
}
inline void axpy(V &a,const V &b,double d){
    for(int i=0;i<D;++i)a[i]+=b[i]*d;
}
inline double weight(const W &w,int i){
    return max(1.e-20,abs(w.a[i]));
}
inline void add(State &a,const State &b,double p){
    for(int i=0;i<D;++i){
        a.m[i]+=p*b.m[i];
        for(int j=0;j<=i;++j)a.c[i][j]+=p*b.c[i][j];
    }
}
inline void sym(State &a){
    for(int i=0;i<D;++i)for(int j=0;j<i;++j)a.c[j][i]=a.c[i][j];
}
inline void outer(State &a,double p){
    for(int i=0;i<D;++i)for(int j=0;j<=i;++j)a.c[i][j]+=p*a.m[i]*a.m[j];
}
inline Bin range(double a,double b){
    double p=a>0?Phi(-a)-Phi(-b):Phi(b)-Phi(a);
    if(p<1.e-13)return {};
    double f=phi(a),g=phi(b),m=(f-g)/p;
    return {p,m,max(0.,1+(a*f-b*g)/p-m*m)};
}
struct Rect {
    double sd, inv, slope, coef[K+1];
    bool soft;
};
// Hermite coefficients of the positive part under the marginal Gaussian.
// Complete all discarded diagonal variance. Schur powers keep the kernel PSD.
void relu(const W &w,const State &z,Bin x,int degree,State &out,Cost &c){
    Rect r[D]; int soft=0;
    c.gaussians++;
    for(int i=0;i<D;++i){
        double m=z.m[i]+x.m*w.a[i],v=max(0.,z.c[i][i]+x.v*sq(w.a[i]));
        Rect &a=r[i];
        a.soft=degree>0 && v>0 && sq(m)<64*v;
        if(!a.soft){
            a.slope=m>0;
            out.m[i]=max(0.,m);
            out.c[i][i]=m>0?v:0;
            continue;
        }
        ++soft;
        a.sd=sqrt(v);a.inv=1/a.sd;
        double t=m*a.inv,g=phi(t);
        a.slope=Phi(t);
        double val=m*a.slope+a.sd*g;
        out.m[i]=max(0.,val);
        out.c[i][i]=degree==1?v*sq(a.slope):max(0.,m*val+v*a.slope-sq(val));
        double h0=1,h1=-t,fac=1;
        for(int k=2;k<=degree;++k){
            fac*=k;
            a.coef[k]=a.sd*g*h0/sqrt(fac);
            double hv=-t*h1-(k-1)*h0;
            h0=h1;h1=hv;
        }
    }
    for(int i=0;i<D;++i)for(int j=0;j<i;++j){
        const Rect &a=r[i],&b=r[j];
        double s=z.c[i][j]+x.v*w.a[i]*w.a[j],q=a.slope*b.slope*s;
        if(degree>1 && a.soft && b.soft){
            double rho=clamp(s*a.inv*b.inv,-1.,1.);
            double e=0;
            for(int k=degree;k>=2;--k)e=(e+a.coef[k]*b.coef[k])*rho;
            q+=e*rho;
        }
        out.c[i][j]=q;
    }
    c.gate+=D*10+soft*(47+max(0,degree-1)*17)+D*(D-1)/2*5+
            soft*(soft-1)/2*(5+max(0,degree-1)*3);
    c.active+=soft;
}

struct Path {
    static constexpr int B=8;
    double d[P][B][D],size[B],prior[B];
    int target[3], rival[3];
    double cuts[3],mu[P][D];
};
// Backward derivatives of six at-risk score contrasts and two live gate drives.
// At each band's analytic x mean, the mask is fixed only in this adjoint pilot.
void backward(const W &w,const Context &ctx,const double *xin,Path &p,Cost &c){
    double prev[D]={},last[D];
    for(int t=0;t<P;++t){
        for(int i=0;i<D;++i)p.mu[t][i]=max(0.,dot(w.r[i],prev)+w.a[i]*xin[t]);
        copy_n(p.mu[t],D,prev);
    }
    for(int i=0;i<D;++i)last[i]=dot(w.r[i],prev);
    p.target[0]=int(ctx.slot[1]);p.target[1]=9;p.target[2]=int(ctx.slot[0]);
    p.cuts[0]=-39;p.cuts[1]=ctx.top[1];p.cuts[2]=ctx.top[0];
    for(int b=0;b<3;++b){
        Bin x=range(p.cuts[b],b==2?39:p.cuts[b+1]);
        V end;
        for(int i=0;i<D;++i)end[i]=max(0.,last[i]+x.m*w.a[i]);
        double s[N];
        for(int i=0;i<N;++i)s[i]=dot(w.o[i],end);
        int y=p.target[b],first=-1;
        for(int k=0;k<2;++k){
            int j=-1;
            for(int i=0;i<N;++i)if(i!=y && i!=first && (j<0 || s[i]>s[j]))j=i;
            if(k==0)p.rival[b]=first=j;
            int id=b*2+k;
            p.prior[id]=x.p;
            p.size[id]=sq(s[y]-s[j]);
            V &v=p.d[P-1][id];fill_n(v,D,0.);
            for(int i=0;i<D;++i)if(end[i]>0)axpy(v,w.r[i],w.o[y][i]-w.o[j][i]);
        }
    }
    double best[D];
    for(int i=0;i<D;++i){
        double m=0,v=0;
        for(int j=0;j<N;++j)m+=w.o[j][i]/N;
        for(int j=0;j<N;++j)v+=sq(w.o[j][i]-m);
        double knot=last[i]/weight(w,i);
        best[i]=v*sq(w.a[i])*sq(phi(knot));
    }
    for(int k=6;k<8;++k){
        int i=max_element(best,best+D)-best;best[i]=-1;
        copy_n(w.r[i],D,p.d[P-1][k]);
        p.prior[k]=.125;
        p.size[k]=sq(.2*w.a[i]);
    }
    for(int t=P-2;t>=0;--t)for(int b=0;b<Path::B;++b){
        V &v=p.d[t][b];fill_n(v,D,0.);
        for(int i=0;i<D;++i)if(p.mu[t+1][i]>0)axpy(v,w.r[i],p.d[t+1][b][i]);
    }
    c.adjoint+=P*D*(D+1)+D*D+3*(79+D+N*D+4*N+2*D*(D+2))+
               D*(4*N+22)+2*D+Path::B*(P-1)*D*(D+1);
}

void advance(const W &w,const State &h,State &z,Cost &c){
    M f;
    for(int i=0;i<D;++i){
        z.m[i]=dot(w.r[i],h.m);
        for(int j=0;j<D;++j)f[i][j]=dot(w.r[i],h.c[j]);
        for(int j=0;j<=i;++j)z.c[i][j]=dot(f[i],w.r[j]);
    }
    c.recurrent+=D*D*(1+D+(D+1)*.5);
}
// For v a pulled-back observable, C v / sd(v) is the state factor it explains.
// Schur-downdate the residual before choosing the next observable.
void reduce(const W &w,const State &h,State &z,const Options &opt,const Path &p,int t,Cost &c){
    if(!opt.rank){advance(w,h,z,c);return;}
    for(int i=0;i<D;++i)z.m[i]=dot(w.r[i],h.m);
    c.recurrent+=D*D;
    M C;copy_n(&h.c[0][0],D*D,&C[0][0]);
    constexpr int B=Path::B;
    double norm[B],scale[D];
    for(int i=0;i<D;++i)scale[i]=1/sq(weight(w,i));
    if(!opt.ranker)for(int b=0;b<B;++b){
        const V &v=p.d[t][b];double e=0;
        for(int i=0;i<D;++i)e+=v[i]*dot(v,C[i]);
        norm[b]=p.prior[b]/max(1.e-25,p.size[b]+max(0.,e));
    }
    c.rank+=D*4+(!opt.ranker)*B*(D*D+D+5);
    for(int i=0;i<D;++i)fill_n(z.c[i],i+1,0.);
    if(opt.ranker==2){
        double eig[D],work[1024];V stddev;
        for(int i=0;i<D;++i){
            double q=sq(w.a[i]);
            for(int l=0;l<D;++l)q+=sq(w.r[i][l]*w.a[l]);
            stddev[i]=max(1.e-15,sqrt(q));
        }
        int n=D,info=0,len=1024;
        for(int i=0;i<D;++i)for(int j=0;j<=i;++j)
            C[i][j]/=stddev[i]*stddev[j];
        dsyev_("V","U",&n,&C[0][0],&n,eig,work,&len,&info);
        if(info)std::abort();
        for(int k=D-1;k>=D-opt.rank && eig[k]>1.e-14;--k){
            V v,u;
            for(int i=0;i<D;++i)v[i]=C[k][i]*stddev[i]*sqrt(eig[k]);
            for(int i=0;i<D;++i){
                u[i]=dot(w.r[i],v);
                for(int j=0;j<=i;++j)z.c[i][j]+=u[i]*u[j];
            }
            c.recurrent+=D*D+D*(D+1)/2+2*D+10;
        }
        c.rank+=8*D*D*D+4*D*D+11*D;
        return;
    }
    for(int k=0;k<opt.rank;++k){
        V u; double d=0,score=1.e-11;
        if(!opt.ranker){
            for(int b=0;b<B;++b){
                const V &v=p.d[t][b];V a;
                for(int i=0;i<D;++i)a[i]=dot(C[i],v);
                double e=dot(v,a);
                if(e*norm[b]>score){
                    d=e;score=e*norm[b];copy_n(a,D,u);
                }
            }
            c.rank+=B*(D*D+D+4);
        }
        if(d==0){
            int idx=-1;double v=1.e-14;
            for(int i=0;i<D;++i){
                double e=C[i][i]*scale[i];
                if(e>v){v=e;idx=i;}
            }
            c.rank+=D*3;
            if(idx<0)break;
            copy_n(C[idx],D,u);d=C[idx][idx];

        }
        double inv=1/sqrt(d);
        for(double &v:u)v*=inv;
        for(int i=0;i<D;++i)axpy(C[i],u,-u[i]);
        V r;
        for(int i=0;i<D;++i){
            r[i]=dot(w.r[i],u);
            for(int j=0;j<=i;++j)z.c[i][j]+=r[i]*r[j];
        }
        c.rank+=11+D+D*D;
        c.recurrent+=D*D+D*(D+1)/2;
    }
}

double win(const W &w,const State &h,int y,int rival,int mode,Cost &c){
    double m[P],s[P][P];V a[P],r[P];int n=0;
    for(int j=0;j<N;++j)if(j!=y && (mode!=3 || j==rival)){
        for(int i=0;i<D;++i)a[n][i]=w.o[y][i]-w.o[j][i];
        m[n]=dot(a[n],h.m);
        for(int i=0;i<D;++i)r[n][i]=dot(h.c[i],a[n]);
        for(int k=0;k<=n;++k)s[n][k]=s[k][n]=dot(a[k],r[n]);
        if(s[n][n]==0 && m[n]==0)m[n]=j<y?-1.:1.;
        ++n;
    }
    c.readout+=n*(2*D+D*D+(n+1)*D/2.);
    double pr=1;
    bool used[P]={};
    for(int left=n;left>0;--left){
        int k=-1;double v=1.e100;
        for(int j=0;j<n;++j)if(!used[j]){
            double sd=sqrt(max(1.e-40,s[j][j]));
            double z=m[j]/sd;
            if(z<v){k=j;v=z;}
        }
        c.readout+=left*13;
        if(k<0 || v>8)break;
        if(v < -8)return 0;
        double prob=Phi(v);pr*=prob;used[k]=true;
        c.readout+=12;
        if(mode==1 || left==1)break;
        if(mode==2)continue;
        double lam=phi(v)/prob,sd=sqrt(max(1.e-40,s[k][k]));
        for(int j=0;j<n;++j)if(!used[j]){
            double g=s[j][k]/sd;
            m[j]+=lam*g;
            for(int i=0;i<n;++i)if(!used[i])s[j][i]-=lam*(lam+v)*g*s[k][i]/sd;
        }
        c.readout+=25+(left-1)*(5+2*(left-1));
    }
    return pr;
}

struct Bands {
    Bin bin[3][8];int count[3];double prob[3];
};
Bands bands(const Context &ctx,Cost &c){
    Bands b={};
    double A=ctx.top[0],B=ctx.top[1],T=ctx.top[2];
    double cuts[3][8]={{-39.,min(0.,B),T,B-.65,B-.24,B-.08,B},
                     {B,min(B+.10,A),min(B+.3,A),(A+B)/2,max(A-.30,B),max(A-.10,B),A},
                     {A,A+.08,A+.24,A+.60,39}};
    for(int k=0;k<3;++k){
        int n=k==2?5:7;
        sort(cuts[k],cuts[k]+n);
        for(int i=0;i<n-1;++i){
            if(cuts[k][i]==cuts[k][i+1])continue;
            Bin t=range(cuts[k][i],cuts[k][i+1]);
            if(t.p>0){b.bin[k][b.count[k]++]=t;b.prob[k]+=t.p;}
            c.setup+=57;
        }
    }
    c.setup+=3*49;
    return b;
}
void finalprob(const W &w,const State &z,const Context &ctx,const Bands &b,
               const Options &opt,const Path &p,double *out,Cost &c){
    for(int l=0;l<3;++l){
        int y=l==1?9:int(ctx.slot[l==0?1:0]);
        double a=0;
        for(int j=0;j<b.count[l];++j){
            State h;Bin x=b.bin[l][j];
            relu(w,z,x,opt.degree,h,c);
            sym(h);
            a+=x.p*win(w,h,y,opt.order==3?p.rival[l]:0,opt.order,c);
            c.readout+=2;
        }
        out[l]=a/max(1.e-25,b.prob[l]);
    }
}

Bin group(const Node &node,int sign){
    Bin a={};
    for(Bin t:node.bins)if(t.p>0 && (!sign || t.m*sign>0)){
        a.p+=t.p;a.m+=t.m*t.p;a.v+=t.p*(t.v+sq(t.m));
    }
    if(a.p){a.m/=a.p;a.v=max(0.,a.v/a.p-sq(a.m));}
    return a;
}
void mix(const W &w,const State &z,const Node &node,int sign,Bin mass,
         const Options &opt,State &h,Cost &c){
    if(opt.simple || !opt.degree){
        relu(w,z,mass,opt.degree,h,c);sym(h);return;
    }
    h={};
    for(Bin x:node.bins)if(x.p>0 && (!sign || x.m*sign>0)){
        State a;relu(w,z,x,opt.degree,a,c);
        outer(a,1.);add(h,a,x.p/mass.p);
        c.gate+=D+D*(D+1)+4;
    }
    outer(h,-1.);sym(h);
    c.gate+=D*(D+1)/2;
}
void propagate(const W &w,const Context &ctx,const Bands &b,const Node &node,int loc,
               int sign,const Options &opt,double *out,Cost &c,State *save=nullptr){
    Bin all=group(node,0),early=sign?group(node,sign):all;
    if(!early.p)return;
    double x[P];bool fixed[P]={};
    fill_n(x,P,all.m);
    x[0]=early.m;
    for(int i=0;i<3;++i){
        int j=int(ctx.slot[i]);x[j]=ctx.top[i];fixed[j]=true;
    }
    if(loc>=0){fixed[loc]=true;x[loc]=node.cap;}
    Path p;
    if((opt.rank && !opt.ranker) || opt.order==3)backward(w,ctx,x,p,c);
    State z={};
    c.setup+=2*L*8+32;
    c.branches++;
    for(int t=0;t<P;++t){
        State h;
        if(fixed[t]){
            relu(w,z,{1.,x[t],0.},opt.degree,h,c);sym(h);
        }else{
            mix(w,z,node,t?0:sign,t?all:early,opt,h,c);
        }
        if(save)save[t]=h;
        reduce(w,h,z,opt,p,t,c);
        c.states++;
    }
    double val[3];
    finalprob(w,z,ctx,b,opt,p,val,c);
    for(int k=0;k<3;++k)out[k]+=early.p*node.p*val[k];
}

// Exact probability over final x at a fixed mean history, including every
// rectifier knot and every winning inequality. Only this control evaluates it.
void anchor(const W &w,const Context &ctx,const Bands &b,const Node &node,int loc,
            double *out,Cost &c){
    Bin all=group(node,0);
    double x[P];fill_n(x,P,all.m);
    for(int i=0;i<3;++i)x[int(ctx.slot[i])]=ctx.top[i];
    if(loc>=0)x[loc]=node.cap;
    V h={},z;
    for(double v:x){
        for(int i=0;i<D;++i)z[i]=dot(w.r[i],h)+w.a[i]*v;
        for(int i=0;i<D;++i)h[i]=max(0.,z[i]);
    }
    double a[D+4]={-39,ctx.top[1],ctx.top[0],39};
    int n=4;
    for(int i=0;i<D;++i){
        z[i]=dot(w.r[i],h);
        if(w.a[i]!=0)a[n++]=clamp(-z[i]/w.a[i],-39.,39.);
    }
    sort(a,a+n);
    c.setup+=P*D*(D+2)+D*D+L*8+D*4+n*n;
    for(int k=1;k<n;++k){
        double l=a[k-1],r=a[k],mid=(l+r)*.5;
        if(r<=l)continue;
        int band=mid<ctx.top[1]?0:(mid<ctx.top[0]?1:2);
        int y=band==1?9:int(ctx.slot[band==0?1:0]);
        V g;
        for(int i=0;i<D;++i){
            bool on=z[i]+w.a[i]*mid>0.;
            h[i]=on?z[i]:0.;g[i]=on?w.a[i]:0.;
        }
        c.readout+=D*4+12;
        double base=dot(w.o[y],h),slope=dot(w.o[y],g);
        c.readout+=2*D;
        for(int j=0;j<N && l<r;++j)if(j!=y){
            double d=base-dot(w.o[j],h),s=slope-dot(w.o[j],g);
            if(s>0)l=max(l,-d/s);
            else if(s<0)r=min(r,-d/s);
            else if(d<0 || (d==0 && j<y))l=r;
            c.readout+=2*D+9;
        }
        if(l<r){out[band]+=node.p*(Phi(r)-Phi(l))/b.prob[band];c.readout+=24;}
    }
}


// Integrate adjacent switches jointly. The incoming bin survives until its next
// use, then sum over it conditional on the newest bin. Never follow a sample.
void delay(const W &w,const Context &ctx,const Bands &b,const Node &node,
           int loc,int sign,const Options &opt,double *out,Cost &c){
    Bin all=group(node,0),early=sign?group(node,sign):all;
    if(!early.p)return;
    double x[P];bool fixed[P]={};
    fill_n(x,P,all.m);x[0]=early.m;
    for(int i=0;i<3;++i){
        int j=int(ctx.slot[i]);x[j]=ctx.top[i];fixed[j]=true;
    }
    if(loc>=0){fixed[loc]=true;x[loc]=node.cap;}
    Path p;
    if((opt.rank && !opt.ranker) || opt.order==3)backward(w,ctx,x,p,c);
    State old[L]={},next[L]={};
    double oldmass[L]={1.},mass[L];
    int n=1;
    c.setup+=2*L*8+32;c.branches++;
    for(int t=0;t<P;++t){
        int nnew=0;
        for(int k=0;k<(fixed[t]?1:L);++k){
            Bin u=fixed[t]?Bin{1.,x[t],0.}:node.bins[k];
            if(u.p<=0 || (!t && sign && u.m*sign<=0))continue;
            mass[nnew]=u.p/(t?1.:early.p);
            State h={};
            if(n==1)relu(w,old[0],u,opt.degree,h,c);
            else {
                for(int j=0;j<n;++j){
                    State a;relu(w,old[j],u,opt.degree,a,c);
                    outer(a,1.);add(h,a,oldmass[j]);
                    c.gate+=D+D*(D+1)+4;
                }
                outer(h,-1.);c.gate+=D*(D+1)/2;
            }
            sym(h);
            reduce(w,h,next[nnew],opt,p,t,c);
            c.states++;++nnew;
        }
        n=nnew;
        for(int k=0;k<n;++k){
            oldmass[k]=mass[k];
            old[k]=next[k];
        }
    }
    for(int k=0;k<n;++k){
        double val[3];
        finalprob(w,old[k],ctx,b,opt,p,val,c);
        for(int j=0;j<3;++j)out[j]+=early.p*node.p*oldmass[k]*val[j];
    }
}

void one(const W &w,const Context &ctx,const Node *nodes,int m,const Options &opt,
         double *out,Cost &c){
    Bands b=bands(ctx,c);
    bool fixed0=ctx.slot[0]==0 || ctx.slot[1]==0 || ctx.slot[2]==0;
    int idx=0;
    for(int loc=-1;loc<P;++loc){
        if((m==0)!=(loc==-1))continue;
        if(loc==ctx.slot[0] || loc==ctx.slot[1] || loc==ctx.slot[2])continue;
        double row[3]={};
        for(int i=0;i<max(1,m);++i){
            const Node &node=nodes[i];
            if(opt.rank==-1)anchor(w,ctx,b,node,loc,row,c);
            else if(opt.simple==2){
                if(opt.split && !fixed0 && loc!=0 && node.cap>0){
                    delay(w,ctx,b,node,loc,-1,opt,row,c);delay(w,ctx,b,node,loc,1,opt,row,c);
                }else delay(w,ctx,b,node,loc,0,opt,row,c);
            }else if(opt.split && !fixed0 && loc!=0 && node.cap>0){
                propagate(w,ctx,b,node,loc,-1,opt,row,c);
                propagate(w,ctx,b,node,loc,1,opt,row,c);
            }else propagate(w,ctx,b,node,loc,0,opt,row,c);
        }
        for(int j=0;j<(m?1:6);++j){
            copy_n(row,3,out+idx*3);++idx;
        }
    }
}
} // namespace

extern "C" void run(int n,const W *w,const Context *x,const Node *tabs,int m,const Options *opt,
                    double *out,Cost *cost){
    for(int i=0;i<n;++i){
        Cost c;
        one(*w,x[i],tabs+i*max(1,m),m,*opt,out+18*i,c);
        cost[i]=c;
    }
}
extern "C" void trace_one(const W *w,const Context *x,const Node *node,int loc,int sign,
                         const Options *opt,double *out,State *h){
    Cost c;Bands b=bands(*x,c);propagate(*w,*x,b,*node,loc,sign,*opt,out,c,h);
}
