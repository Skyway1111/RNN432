// Four-input audit. Exact dyadic weights and signs, outward fixed-point bounds.
// The only floating input is the stored binary64 weight vector.
#include <gmpxx.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using Z=mpz_class;
using Q=mpq_class;
using V=std::array<Z,4>;
using Mask=uint64_t;
#ifndef PROOF_DEGREE
#define PROOF_DEGREE 18
#endif
constexpr int bits=144, k=PROOF_DEGREE;
const Z one=Z(1)<<bits;

Z floorq(const Z &x,const Z &y){Z z;mpz_fdiv_q(z.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());return z;}
Z ceilq(const Z &x,const Z &y){Z z;mpz_cdiv_q(z.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());return z;}

struct I{
    Z lo,hi;
    I()=default;
    I(int n):lo(n*one),hi(lo){}
    explicit I(const Z &n):lo(n*one),hi(lo){}
    explicit I(const Q &q):lo(floorq(q.get_num()*one,q.get_den())),hi(ceilq(q.get_num()*one,q.get_den())){}
    I(Z a,Z b):lo(std::move(a)),hi(std::move(b)){}
};
I operator+(const I &a,const I &b){return {a.lo+b.lo,a.hi+b.hi};}
I operator-(const I &a,const I &b){return {a.lo-b.hi,a.hi-b.lo};}
I operator*(const I &a,const I &b){
    Z l,h;
    if(a.lo>=0 && b.lo>=0){l=a.lo*b.lo;h=a.hi*b.hi;}
    else if(a.hi<=0 && b.lo>=0){l=a.lo*b.hi;h=a.hi*b.lo;}
    else if(a.lo>=0 && b.hi<=0){l=a.hi*b.lo;h=a.lo*b.hi;}
    else if(a.hi<=0 && b.hi<=0){l=a.hi*b.hi;h=a.lo*b.lo;}
    else{
        Z p=a.lo*b.lo,q=a.lo*b.hi,r=a.hi*b.lo,s=a.hi*b.hi;
        l=std::min({p,q,r,s});h=std::max({p,q,r,s});
    }
    return {l>>bits,-((-h)>>bits)};
}
I operator/(const I &a,const I &b){
    assert(b.lo>0);
    return {floorq(a.lo*one,a.lo<0?b.lo:b.hi),ceilq(a.hi*one,a.hi<0?b.hi:b.lo)};
}
I operator*(int n,const I &a){
    if(n<0)return {a.hi*n,a.lo*n};
    return {a.lo*n,a.hi*n};
}
I operator/(const I &a,int n){assert(n>0);return {floorq(a.lo,n),ceilq(a.hi,n)};}
I root(const I &a){
    assert(a.lo>=0);
    return {sqrt(Z(a.lo*one)),sqrt(Z(a.hi*one))+1};
}
I angle(I z){
    // Positive atan, two half angles then an alternating series enclosure.
    assert(z.lo>=0);
    for(int i=0;i<2;i++)z=z/(1+root(1+z*z));
    assert(3*z.hi<one);
    static const auto a=[](){
        std::array<I,23>x;
        for(int j=0;j<=22;j++)x[j]=I(1)/(2*j+1);
        return x;
    }();
    I t(0,a[22].hi),zz=z*z;
    for(int j=21;j>=0;j--)t=a[j]-zz*t;
    return 4*(z*t);
}

V mul(const Z &s,const V& a){return {s*a[0],s*a[1],s*a[2],s*a[3]};}
V add(const V& a,const V& b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2],a[3]+b[3]};}
Z dot(const V& a,const V& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];}
V primitive(V a){
    Z g=gcd(gcd(a[0],a[1]),gcd(a[2],a[3]));
    assert(g!=0);
    if(g!=1)for(Z &x:a)x/=g;
    return a;
}
I norm(const V &a){return root(I(dot(a,a)));}
V cross(const V &a,const V &b,const V &c){
    Z ab=b[0]*c[1]-c[0]*b[1],ac=b[0]*c[2]-c[0]*b[2],ad=b[0]*c[3]-c[0]*b[3];
    Z bc=b[1]*c[2]-c[1]*b[2],bd=b[1]*c[3]-c[1]*b[3],cd=b[2]*c[3]-c[2]*b[3];
    return {a[1]*cd-a[2]*bd+a[3]*bc,-a[0]*cd+a[2]*ad-a[3]*ac,
            a[0]*bd-a[1]*ad+a[3]*ab,-a[0]*bc+a[1]*ac-a[2]*ab};
}

struct Rule{
    I co[k+1],delta,pi;
    Rule(){
        std::array<Z,k+2>a{},b{};
        a[0]=1;b[0]=-1;b[1]=2;
        for(int j=0;j<k;j++){
            for(int t=k+1;t>=0;t--)a[t]=-a[t]-2*b[t]+(t?Z(4*b[t-1]):Z(0));
            a.swap(b);
        }
        Q mean=0,u=1;
        for(int j=0;j<=k+1;j+=2){mean+=u*b[j];u*=j+1;u/=j+4;}
        delta=I(Q(1/abs(mean)));
        Q f[k+3];
        for(int j=k+1;j>0;j--){
            f[j-1]=(-Q(b[j])/mean+(j+1)*f[j+1])/(j+2);
            co[j-1]=I(f[j-1]);
        }
        assert(-f[1]==1-Q(b[0])/mean);
        pi=16*angle(I(1)/5)-4*angle(I(1)/239);
    }
};
const Rule rule;

struct Ray{V x;Mask active;};
struct Cell{std::vector<Ray> p;std::vector<V> h;};
bool adjacent(const Cell &c,int i,int j){
    Mask s=c.p[i].active&c.p[j].active;
    if(__builtin_popcountll(s)<2)return false;
    for(int t=0;t<int(c.p.size());t++)if(t!=i&&t!=j&&(c.p[t].active&s)==s)return false;
    return true;
}
int cut(const Cell &c,const V &h,Cell &yes,Cell *no=nullptr){
    std::vector<int>a,b;
    std::vector<Z> z;
    for(int i=0;i<int(c.p.size());i++){
        z.push_back(dot(c.p[i].x,h));
        if(z[i]>0)a.push_back(i);
        if(z[i]<0)b.push_back(i);
    }
    if(b.empty())return 1;
    if(a.empty())return -1;
    assert(c.h.size()<63);
    Mask bit=Mask(1)<<c.h.size();
    yes.h=c.h;yes.h.push_back(primitive(h));
    if(no){no->h=c.h;no->h.push_back(mul(-1,yes.h.back()));}
    for(int i=0;i<int(c.p.size());i++){
        if(z[i]>=0)yes.p.push_back({c.p[i].x,c.p[i].active|(z[i]==0?bit:0)});
        if(no&&z[i]<=0)no->p.push_back({c.p[i].x,c.p[i].active|(z[i]==0?bit:0)});
    }
    for(int i:a)for(int j:b)if(adjacent(c,i,j)){
        V r=primitive(add(mul(z[i],c.p[j].x),mul(-z[j],c.p[i].x)));
        Mask active=bit|(c.p[i].active&c.p[j].active);
        yes.p.push_back({r,active});
        if(no)no->p.push_back({r,active});
    }
    assert(yes.p.size()>=4 && (!no||no->p.size()>=4));
    return 0;
}

struct Check{
    int d,side,leaves=0,wins=0,edges=0;
    V basis[4],H[4][8],G[4][8];
    std::vector<Z>w;
    Z base[4];
    I sum;

    void volume(const Cell &c){
        int count=int(c.p.size());
        std::vector<I> length;
        for(const auto &r:c.p)length.push_back(norm(r.x));
        for(int f=0;f<int(c.h.size());f++){
            const V &h=c.h[f];
            if(!h[0])continue;
            std::vector<int> ids;
            V center{};
            for(int j=0;j<count;j++)if((c.p[j].active>>f)&1){
                ids.push_back(j);
                center=add(center,c.p[j].x);
            }
            // Three distinct extreme rays in a pointed face of R^4 span dimension three.
            if(ids.size()<3)continue;
            I nh=norm(h),beta=side*I(h[0])/nh;
            I M[k+1];
            int anchor=ids[0],nf=0;
            const V &o=c.p[anchor].x;
            for(int i:ids)for(int j:ids)if(i<j && adjacent(c,i,j)){
                nf++;edges++;
                const V &a=c.p[i].x,&b=c.p[j].x;
                V g=cross(h,a,b);
                Z s=dot(g,center);assert(s!=0);
                if(s<0)g=mul(-1,g);
                I ng=norm(g),ab=length[i]*length[j];
                I cosine=I(dot(a,b))/ab,sine=ng/(nh*ab);
                assert(sine.lo>0);
                Z det=abs(dot(g,o));
                if(det!=0){
                    I num=I(det)/(nh*ab*length[anchor]);
                    I den=1+cosine+I(dot(a,o))/(length[i]*length[anchor])+I(dot(b,o))/(length[j]*length[anchor]);
                    M[0]=M[0]+2*angle(num/den);
                }
                I x=side*I(a[0])/length[i],y=side*I(b[0])/length[j];
                I ta=(y-cosine*x)/sine,tb=(x-cosine*y)/sine;
                I rho=x*x+ta*ta,step=side*I(g[0])/ng;
                I e[2]={2*angle(sine/(1+cosine)),0};
                I pa=1,pb=1;
                for(int l=0;l<k;l++){
                    if(l){
                        e[l%2]=((l-1)*(rho*e[l%2])+pa*ta+pb*tb)/l;
                        pa=pa*x;pb=pb*y;
                    }
                    M[l+1]=M[l+1]+step*e[l%2];
                }
            }
            assert(nf==int(ids.size()));
            I scale=1-beta*beta;
            for(int l=1;l<=k;l++){
                if(l>1)M[l]=M[l]+(l-1)*(scale*M[l-2]);
                M[l]=M[l]/(l+1);
            }
            I projected;
            for(int l=0;l<=k;l++)projected=projected+M[l]*rule.co[l];
            sum=sum+beta*projected;
        }
    }

    void score(const Cell &c,int y){
        leaves++;
        Cell winner;
        const Cell *p=&c;
        for(int j=0;j<4;j++)if(j!=y){
            V v{};
            int o=d*(d+1);
            for(int i=0;i<d;i++)v=add(v,mul(w[o+y*d+i]-w[o+j*d+i],H[3][i]));
            if(v==V{}){if(j<y)return;continue;}
            Cell q;
            int u=cut(*p,v,q);
            if(u<0)return;
            if(!u){winner=std::move(q);p=&winner;}
        }
        wins++;
        volume(*p);
    }
    void layer(const Cell &p,int t,int top,int runner){
        if(t==4)return score(p,runner);
        for(int i=0;i<d;i++){
            V z=mul(base[t]*w[i],basis[t]);
            if(t)for(int j=0;j<d;j++)z=add(z,mul(w[d+i*d+j],H[t-1][j]));
            G[t][i]=z;
        }
        gate(p,t,0,top,runner);
    }
    void gate(const Cell &p,int t,int i,int top,int runner){
        Cell a,b;
        if(i<d){
            int u=cut(p,G[t][i],a,&b);
            if(u>=0){H[t][i]=G[t][i];gate(u?p:a,t,i+1,top,runner);}
            if(u<=0){H[t][i]={};gate(u?p:b,t,i+1,top,runner);}
            return;
        }
        if(!t)return layer(p,t+1,t,-1);
        int u=cut(p,add(basis[t],mul(-1,basis[top])),a,&b);
        if(u>=0)layer(u?p:a,t+1,t,top);
        if(u>0)return;
        const Cell &rest=u?p:b;
        if(runner<0)return layer(rest,t+1,top,t);
        Cell e,f;
        int v=cut(rest,add(basis[t],mul(-1,basis[runner])),e,&f);
        if(v>=0)layer(v?rest:e,t+1,top,t);
        if(v<=0)layer(v?rest:f,t+1,top,runner);
    }

    I run(const double *in){
        Z common=1;
        int count=d*(d+5);
        for(int i=0;i<count;i++)common=std::max(common,Q(in[i]).get_den());
        for(int i=0;i<count;i++){
            Q q(in[i]);q*=common;
            assert(q.get_den()==1);
            w.push_back(q.get_num());
        }
        for(int i=0;i<4;i++){basis[i][i]=1;base[i]=i?Z(base[i-1]*common):Z(1);}
        for(int mask=0;mask<16;mask++){
            Cell p;
            for(int i=0;i<4;i++){
                int sign=(mask>>i)&1?-1:1;
                V r=mul(sign,basis[i]);
                p.p.push_back({r,Mask(15^(1<<i))});
                p.h.push_back(r);
            }
            side=(mask&1)?-1:1;
            layer(p,0,-1,-1);
        }
        I area=sum/(2*(rule.pi*rule.pi));
        return area/I(one-rule.delta.hi,one+rule.delta.hi);
    }
};
}
extern "C" void certify(int d,const double *w,char *output){
    assert(d>0 && d<=8);
    Check a{};
    a.d=d;
    I p=a.run(w);
    assert(p.hi>=p.lo);
    int n=std::snprintf(output,512,"%s %s %d %d %d %d",p.lo.get_str().c_str(),p.hi.get_str().c_str(),
                        bits,a.leaves,a.wins,a.edges);
    assert(n<512);
}
