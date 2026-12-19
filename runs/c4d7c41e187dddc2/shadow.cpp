// A projected hidden coordinate is m + sum_j f_j(x_j). On each bin, f_j=c+b*(x-mu)/sd.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using std::array;
constexpr int D=16, T=10, J=7;
using Weights=struct Weights_ { double a[D], r[D][D], o[T][D]; };
struct Context { double i,j,k,A,B,U; };
struct Charge {
    long mac=0, algebra=0, integrals=0, switches=0;
    void emit(double *out) const {
        out[0]=mac; out[1]=algebra; out[2]=integrals; out[3]=switches;
    }
};
double phi(double x) { return .398942280401432678*std::exp(-.5*x*x); }
double tail(double x) { return .5*std::erfc(x*.7071067811865475244); }
double mass(double l,double h) { return l>=0?tail(l)-tail(h):tail(-h)-tail(-l); }

// Integral of 1,t,t^2,t^3 against the unnormalized normal, t=(x-c)/d.
// Short spans avoid subtractive cancellation by integrating the smooth density locally.
struct Moments { double z=0,v=0,w=0,q=0; };
Moments moments(double l,double h,double c,double d,Charge &cost) {
    Moments m;
    if(h-l<.125) {
        constexpr double nodes[]={-.906179845938664,-.538469310105683,0,.538469310105683,.906179845938664};
        constexpr double weights[]={.236926885056189,.478628670499366,.568888888888889,.478628670499366,.236926885056189};
        double f=(h+l)*.5,r=(h-l)*.5;
        for(int i=0;i<5;i++){
            double x=f+r*nodes[i],p=weights[i]*r*phi(x),t=(x-c)/d;
            m.z+=p; m.v+=p*t; m.w+=p*t*t; m.q+=p*t*t*t;
        }
        cost.integrals+=118;
    } else {
        double a=phi(l),b=phi(h),u=(l-c)/d,v=(h-c)/d;
        m.z=mass(l,h);
        m.v=(a-b-c*m.z)/d;
        m.w=(u*a-v*b+m.z/d-c*m.v)/d;
        m.q=(u*u*a-v*v*b+2*m.v/d-c*m.w)/d;
        cost.integrals+=74;
    }
    return m;
}
struct Bin {
    double l,h,mu,sd,inv,p;
    void setup(double x,double y,Charge &cost) {
        l=x; h=y;
        double mid=(x+y)/2;
        auto m=moments(l,h,mid,1,cost);
        inv=1/m.z;
        mu=mid+m.v*inv;
        sd=std::sqrt(std::max(0.,m.w*inv-m.v*m.v*inv*inv));
        cost.algebra+=22;
    }
};
template<int B> struct Law {
    Bin a[B];
    void init(const double *z,Charge &cost) {
        double total=0;
        for(int i=0;i<B;i++){ a[i].setup(z[i],z[i+1],cost); total+=1/a[i].inv; }
        for(auto &v:a) v.p=1/(v.inv*total);
        cost.algebra+=5*B;
    }
    double mean() const {
        double x=0;
        for(auto &v:a) x+=v.p*v.mu;
        return x;
    }
};

struct Projection {
    double p=0,m=0,b=0,g=0;
};
// Physical y(x)=a+b*(x-mu)/sd. The other factors have variance r^2/3.
Projection hinge(const Bin &v,double a,double b,double r,Charge &cost){
    cost.algebra+=14;
    double t=b/v.sd,yl=a+t*(v.l-v.mu),yh=a+t*(v.h-v.mu);
    if(std::min(yl,yh)>=r && std::max(yl,yh)>0) return {1,a,b,1};
    if(std::max(yl,yh)<=-r) return {};
    double l=v.l,h=v.h;
    Projection s;
    if(t!=0){
        double u=std::clamp(v.mu+(-a-r)/t,v.l,v.h);
        double w=std::clamp(v.mu+(-a+r)/t,v.l,v.h);
        l=std::min(u,w); h=std::max(u,w);
        double x=t>0?h:v.l,y=t>0?v.h:l;
        cost.algebra+=18;
        if(y>x){
            auto m=moments(x,y,v.mu,v.sd,cost);
            s={m.z,m.z*a+m.v*b,m.v*a+m.w*b,m.z};
            cost.algebra+=4;
        }
    }
    if(h>l && r>0){
        double c=(l+h)*.5,d=(h-l)*.5;
        auto m=moments(l,h,c,d,cost);
        double u=.5+.5*(a+t*(c-v.mu))/r,w=.5*t*d/r;
        double p=u*m.z+w*m.v,p1=u*m.v+w*m.w,p2=u*m.w+w*m.q;
        double q=u*p+w*p1,q1=u*p1+w*p2,z=u*q+w*q1;
        s.p+=p; s.m+=r*q; s.b+=r*((c-v.mu)*q+d*q1)/v.sd;
        s.g+=3*q-2*z;
        cost.algebra+=41;
    }
    cost.algebra+=6;
    return {std::clamp(s.p*v.inv,0.,1.),std::max(0.,s.m*v.inv),s.b*v.inv,std::clamp(s.g*v.inv,0.,1.)};
}

enum Mode { Unif, Linear, Gaussian };
template<int B> struct State {
    static constexpr int K=B==1?1:2*B;
    double f[1+J*K];
    double &mean(){ return f[0]; }
    void add(double w,const State &a,int n){
        for(int j=0;j<=n*K;j++) f[j]+=w*a.f[j];
    }
    void clear(int n){ std::fill(f,f+1+K*n,0.); }
    void inject(double w,const Law<B> &a,int n){
        double m=a.mean();
        mean()+=w*m;
        for(int i=0;i<B;i++){
            auto &v=a.a[i];
            if constexpr(B>1) f[1+n*K+2*i]=w*(v.mu-m);
            f[1+n*K+2*i+(B>1)]=w*v.sd;
        }
    }
    // Orthogonal local projection. Off-axis variables retain only their joint slope.
    double rectify(const Law<B>* const *laws,int n,Mode mode,Charge &cost) {
        if(!n){
            double p=mean()>0;
            mean()=std::max(0.,mean());
            cost.algebra+=2;
            return p;
        }
        double s=0,best=0;
        int axis=0;
        for(int j=0;j<n;j++){
            const double *q=f+1+j*K;
            double z=0;
            if constexpr(B==1) z=q[0]*q[0];
            else for(int i=0;i<B;i++)
                z+=laws[j]->a[i].p*(q[2*i]*q[2*i]+q[2*i+1]*q[2*i+1]);
            if(z>best){s+=best; best=z;axis=j;} else s+=z;
        }
        cost.algebra+=n*(B==1?3:3*B+2)+4;
        if(best==0){
            double p=mean()>0;
            mean()=std::max(0.,mean());
            return p;
        }
        if(mode==Gaussian){
            double scale=std::sqrt(s+best),t=mean()/scale,p=tail(-t);
            mean()=std::max(0.,mean()*p+scale*phi(t));
            for(int i=1;i<=n*K;i++) f[i]*=p;
            cost.algebra+=38+n*K;
            return p;
        }
        double r=mode==Linear?0.:std::sqrt(3*s);
        cost.algebra+=mode==Linear?0:11;
        double p=0,m=0,g=0;
        double *q=f+1+axis*K;
        Projection z[B];
        for(int i=0;i<B;i++){
            const auto &v=laws[axis]->a[i];
            z[i]=hinge(v,mean()+(B==1?0:q[2*i]),q[2*i+(B>1)],r,cost);
            p+=v.p*z[i].p; m+=v.p*z[i].m; g+=v.p*z[i].g;
        }
        cost.algebra+=4*B+2;
        if(p<=0){clear(n); return 0;}
        if(p>=1) return 1;
        cost.switches++;
        for(int i=1;i<=n*K;i++) f[i]*=g;
        mean()=m;
        for(int i=0;i<B;i++){
            if constexpr(B>1) q[2*i]=z[i].m-m;
            q[2*i+(B>1)]=z[i].b;
        }
        cost.algebra+=n*K+B;
        return p;
    }
};
template<int B> struct Engine {
    using S=State<B>;
    const Weights &w;
    const Context &c;
    Mode mode;
    Charge cost;
    Law<B> laws[4]; // lower and three arrival bands
    double prob[3];
    double *gates;
    struct Current {
        S h[D]{};
        int n=0;
        const Law<B> *law[J]{};
    };
    void init(const double *z){
        for(int j=0;j<4;j++) laws[j].init(z+j*(B+1),cost);
        double u=tail(c.U),a=tail(c.A),b=tail(c.B);
        prob[0]=(u-b)/u; prob[1]=(b-a)/u; prob[2]=a/u;
        cost.algebra+=3*10+5+4*(B+1)*180; // quantile design incl inverses
    }
    void advance(Current &u,int t,int q,int band,double p,const Law<B> *lower=nullptr){
        int fixed=t==c.i || t==c.j || t==q;
        double x=t==c.i?c.A:t==c.j?c.B:c.U;
        if(!fixed) u.law[u.n]=lower?lower:&laws[t==c.k?band+1:0];
        S next[D];
        for(int i=0;i<D;i++){
            S &z=next[i];
            z.clear(u.n);
            if(t) for(int j=0;j<D;j++) z.add(w.r[i][j],u.h[j],u.n);
            if(fixed) z.mean()+=w.a[i]*x;
            else z.inject(w.a[i],*u.law[u.n],u.n);
            double activation=z.rectify(u.law,u.n+!fixed,mode,cost);
            if(gates) gates[t*D+i]+=p*activation;
        }
        cost.mac+=(t?D*D*(1+S::K*u.n):0)+D*(fixed?1:4*B+1);
        cost.algebra+=12+D;
        u.n+=!fixed;
        for(int i=0;i<D;i++)
            std::copy_n(next[i].f,1+u.n*S::K,u.h[i].f);
    }
    double win(Current &v,int target){
        S out[T]{};
        int order[T];
        for(int i=0;i<T;i++){
            for(int j=0;j<D;j++) out[i].add(w.o[i][j],v.h[j],v.n);
            order[i]=i;
        }
        cost.mac+=T*D*(1+S::K*v.n);
        std::sort(order,order+T,[&](int a,int b){return out[a].mean()>out[b].mean();});
        cost.algebra+=48;
        int first=order[0]==target;
        S rival=out[order[first]];
        for(int i=first+1;i<T;i++){
            if(order[i]==target) continue;
            auto more=out[order[i]];
            more.add(-1,rival,v.n);
            more.rectify(v.law,v.n,mode,cost);
            rival.add(1,more,v.n);
            cost.mac+=2*(1+S::K*v.n);
        }
        auto contrast=out[target];
        contrast.add(-1,rival,v.n);
        cost.mac+=1+S::K*v.n;
        bool tied=true;
        for(int i=0;i<=S::K*v.n;i++) tied=tied&&(contrast.f[i]==0.);
        if(tied) {
            for(int i=0;i<target;i++){
                bool eq=true;
                for(int j=0;j<=S::K*v.n;j++) eq=eq&&(out[i].f[j]==out[target].f[j]);
                if(eq) return 0.;
            }
            return 1.;
        }
        return contrast.rectify(v.law,v.n,mode,cost);
    }
    // Split lower signs before the first fixed input. Rejoin once the fixed input is consumed.
    Current prefix(int end,int q,double weight,int depth){
        Current joint;
        int split=(end>=2 && c.U>0)?std::min(end,depth):0;
        if(!split || B==1){
            for(int t=0;t<=end;t++) advance(joint,t,q,0,weight);
            return joint;
        }
        Law<B> signs[2]={laws[0],laws[0]};
        double prob[2]={};
        for(int i=0;i<B;i++) prob[i>=B/2]+=laws[0].a[i].p;
        for(int h=0;h<2;h++) for(int i=0;i<B;i++)
            signs[h].a[i].p=(h==(i>=B/2))?signs[h].a[i].p/prob[h]:0.;
        joint.n=end;
        for(int t=0;t<end;t++) joint.law[t]=&laws[0];
        cost.algebra+=B*6+20;
        for(int mask=0;mask<(1<<split);mask++){
            Current v;
            double wgt=1;
            for(int t=0;t<split;t++) wgt*=prob[mask>>t&1];
            for(int t=0;t<end;t++) advance(v,t,q,0,weight*wgt,t<split?&signs[mask>>t&1]:nullptr);
            advance(v,end,q,0,weight*wgt);
            // Project each branch back into the original per-variable basis.
            for(int i=0;i<D;i++) joint.h[i].mean()+=wgt*v.h[i].mean();
            for(int t=0;t<end;t++){
                int bit=mask>>t&1;
                double a=t<split?wgt/prob[bit]:wgt;
                for(int b=0;b<B;b++) if(t>=split || (b>=B/2)==bit){
                    int k=1+t*S::K+2*b;
                    for(int i=0;i<D;i++){
                        joint.h[i].f[k]+=a*(v.h[i].mean()+v.h[i].f[k]);
                        joint.h[i].f[k+1]+=a*v.h[i].f[k+1];
                    }
                    cost.algebra+=3*D;
                }
            }
            cost.algebra+=D+end*6;
        }
        for(auto &h:joint.h) for(int j=1;j<=end*S::K;j+=2) h.f[j]-=h.mean();
        cost.algebra+=D*end*B;
        return joint;
    }
    void solve(double *out,int depth){
        int first=std::min(c.i,c.j),k=c.k;
        Current common[T+1];
        if(first<7){
            common[first+1]=prefix(first,-1,(7-first)/7.,depth);
            int left=7-first;
            for(int t=first+1;t<k;t++){
                if(t!=c.i && t!=c.j) left--;
                if(!left) break;
                common[t+1]=common[t];
                advance(common[t+1],t,-1,0,left/7.);
            }
        }
        for(int q=0;q<T;q++){
            if(q==c.i || q==c.j || q==c.k) continue;
            Current v;
            int begin=std::min(q,k);
            if(q<first) {
                v=prefix(q,q,1./7,depth);
                begin=q+1;
            } else v=common[begin];
            for(int t=begin;t<k;t++) advance(v,t,q,0,1./7);
            for(int band=0;band<3;band++){
                Current u=v;
                for(int t=k;t<T;t++) advance(u,t,q,band,prob[band]/7);
                *out++=win(u,band==0?c.j:band==1?c.k:c.i);
            }
        }
    }
};

template<int B> void calc(const Weights &w,int n,const Context *c,const double *z,int mode,
                         double *pred,double *gate,double *cost){
    for(int i=0;i<n;i++){
        Engine<B> solver{w,c[i],Mode(mode%10),{}, {}, {},gate?gate+160*i:nullptr};
        solver.init(z+i*4*(B+1));
        solver.solve(pred+21*i,mode/10);
        solver.cost.emit(cost+4*i);
    }
}
} // namespace
extern "C" void project(const Weights *w,int n,const Context *c,const double *z,int bins,int mode,
                          double *pred,double *gate,double *cost){
    auto f=bins==1?calc<1>:bins==2?calc<2>:bins==4?calc<4>:calc<8>;
    f(*w,n,c,z,mode,pred,gate,cost);
}
extern "C" void check_hinge(int n,const double *in,double *out){
    for(int i=0;i<n;i++,in+=5,out+=4) {
        Bin v;
        Charge cost;
        v.setup(in[0],in[1],cost);
        auto z=hinge(v,in[2]+in[3]*v.mu,in[3]*v.sd,in[4],cost);
        out[0]=z.p; out[1]=z.m; out[2]=z.b; out[3]=z.g;
    }
}

namespace {
struct Aff { double a,b; double operator()(double x) const { return a+b*x; } };
// Independent rank-only rival. Keep the six lower inputs at their true conditional mean.
// Split every physical arrival interval at every live ReLU root, intersect the nine affine tests.
struct Line {
    const Weights &w;
    const Context &c;
    double *act;
    long work=0;
    double lo,hi,p,m;
    int q,y;
    double split(double l,double h,int t,const Aff *prev,double weight) {
        if(t==T){
            Aff logits[T]{};
            for(int i=0;i<T;i++){
                for(int j=0;j<D;j++){
                    logits[i].a+=w.o[i][j]*prev[j].a;
                    logits[i].b+=w.o[i][j]*prev[j].b;
                }
            }
            work+=2*T*D;
            for(int i=0;i<T;i++) if(i!=y){
                double a=logits[y].a-logits[i].a,b=logits[y].b-logits[i].b;
                work+=8;
                if(b>0) l=std::max(l,-a/b);
                else if(b<0) h=std::min(h,-a/b);
                else if(a<0 || (a==0 && i<y)) return 0.;
                if(l>=h) return 0.;
            }
            work+=23;
            return mass(l,h);
        }
        double x=t==c.i?c.A:t==c.j?c.B:t==c.k?0.:t==q?c.U:m;
        Aff z[D];
        double cuts[D+2]={l,h};
        int count=2;
        for(int i=0;i<D;i++){
            z[i]={w.a[i]*x,t==c.k?w.a[i]:0.};
            if(t) for(int j=0;j<D;j++){
                z[i].a+=w.r[i][j]*prev[j].a;
                if(t>c.k) z[i].b+=w.r[i][j]*prev[j].b;
            }
            if(z[i].b!=0) {
                double cut=-z[i].a/z[i].b;
                if(l<cut && cut<h) cuts[count++]=cut;
            }
        }
        work+=(t?D*D*(1+(t>c.k)):0)+D*6+4*count;
        std::sort(cuts,cuts+count);
        double sum=0;
        for(int u=1;u<count;u++){
            if(cuts[u]==cuts[u-1]) continue;
            double mid=(cuts[u]+cuts[u-1])/2;
            Aff now[D]{};
            double part=count==2?weight:mass(cuts[u-1],cuts[u])*p;
            for(int i=0;i<D;i++){
                if(z[i](mid)>0) {
                    now[i]=z[i];
                    act[t*D+i]+=part;
                }
            }
            work+=2*D+3;
            sum+=split(cuts[u-1],cuts[u],t+1,now,part);
        }
        return sum;
    }
    void solve(double *result){
        m=-phi(c.U)/tail(-c.U);
        p=1./(7*mass(c.U,9.));
        double edges[]={c.U,c.B,c.A,9.};
        for(q=0;q<T;q++){
            if(q==c.i || q==c.j || q==c.k) continue;
            for(int b=0;b<3;b++){
                lo=edges[b]; hi=edges[b+1];
                y=b==0?c.j:b==1?c.k:c.i;
                double pr=mass(lo,hi);
                *result++=split(lo,hi,0,nullptr,p*pr)/pr;
                work+=24;
            }
        }
    }
};

// Conditional truth and point controls use the actual recurrence on independent or Sobol inputs.
// Rows are packed by context, fourth slot, band, then draw, with the 7 independent inputs in time order.
template<bool Gate> void sim(const Weights &w,const Context &c,const double *&x,
                             const int *sizes,double *out,double *gates) {
    constexpr int V=32;
    double probs[]={tail(c.U),tail(c.B),tail(c.A),0};
    for(int q=0;q<T;q++){
        if(q==c.i || q==c.j || q==c.k) continue;
        for(int b=0;b<3;b++){
            int n=sizes[b],y=b==0?c.j:b==1?c.k:c.i;
            double factor=(probs[b]-probs[b+1])/(probs[0]*7*n);
            int hits=0,counts[T*D]{};
            for(int start=0;start<n;start+=V){
                int z=std::min(V,n-start);
                alignas(64) double a[2][D][V],values[V];
                int slot=0;
                for(int t=0;t<T;t++){
                    if(t==c.i || t==c.j || t==q){
                        double v=t==c.i?c.A:t==c.j?c.B:c.U;
                        std::fill_n(values,V,v);
                    } else {
                        for(int j=0;j<z;j++) values[j]=x[(start+j)*J+slot];
                        std::fill(values+z,values+V,0.);
                        slot++;
                    }
                    for(int i=0;i<D;i++){
                        double *v=a[t%2][i];
                        for(int j=0;j<V;j++) v[j]=w.a[i]*values[j];
                        if(t) for(int k=0;k<D;k++)
                            for(int j=0;j<V;j++) v[j]+=w.r[i][k]*a[1-t%2][k][j];
                        if constexpr(Gate) {
                            int ct=0;
                            for(int j=0;j<z;j++) ct+=v[j]>0;
                            counts[t*D+i]+=ct;
                        }
                        for(int j=0;j<V;j++) v[j]=std::max(v[j],0.);
                    }
                }
                alignas(64) double best[V];
                int selected[V];
                for(int i=0;i<T;i++){
                    std::fill_n(values,V,0.);
                    for(int k=0;k<D;k++) for(int j=0;j<V;j++) values[j]+=w.o[i][k]*a[1][k][j];
                    for(int j=0;j<V;j++) {
                        if(!i || values[j]>best[j]) {best[j]=values[j]; selected[j]=i;}
                    }
                }
                for(int j=0;j<z;j++) hits+=selected[j]==y;
            }
            *out++=double(hits)/n;
            if constexpr(Gate) for(int j=0;j<T*D;j++) gates[j]+=factor*counts[j];
            x+=n*J;
        }
    }
}
} // namespace

extern "C" void rank_only(const Weights *w,int n,const Context *c,double *pred,double *gate,double *cost){
    for(int i=0;i<n;i++){
        Line line{*w,c[i],gate+i*160,0,0,0,0,0,0,0};
        line.solve(pred+21*i);
        cost[4*i]=line.work+50;
    }
}
extern "C" void simulate(const Weights *w,int n,const Context *c,const double *x,const int *sizes,
                         double *out,double *gates){
    for(int i=0;i<n;i++){
        if(gates) sim<true>(*w,c[i],x,sizes+3*i,out+21*i,gates+160*i);
        else sim<false>(*w,c[i],x,sizes+3*i,out+21*i,nullptr);
    }
}
