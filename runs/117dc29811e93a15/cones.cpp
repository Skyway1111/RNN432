// Direction of the prefix fixed. Its chi length and three final arrivals stay symbolic.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using V = std::array<double,4>;
constexpr int NV=160, NF=80, K=30;
constexpr double pi=3.14159265358979323846;
inline V operator+(V a,V b){for(int i=0;i<4;i++) a[i]+=b[i]; return a;}
inline V operator-(V a,V b){for(int i=0;i<4;i++) a[i]-=b[i]; return a;}
inline V operator*(double k,V a){for(double &x:a)x*=k; return a;}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];}
inline double norm(V a){return std::sqrt(dot(a,a));}
inline V unit(V a){return (1/norm(a))*a;}
inline V cross(V a,V b,V c){
    double ab=b[0]*c[1]-c[0]*b[1], ac=b[0]*c[2]-c[0]*b[2], ad=b[0]*c[3]-c[0]*b[3];
    double bc=b[1]*c[2]-c[1]*b[2], bd=b[1]*c[3]-c[1]*b[3], cd=b[2]*c[3]-c[2]*b[3];
    return {a[1]*cd-a[2]*bd+a[3]*bc,-a[0]*cd+a[2]*ad-a[3]*ac,
            a[0]*bd-a[1]*ad+a[3]*ab,-a[0]*bc+a[1]*ac-a[2]*ab};
}

struct Face {V normal; int start,size;};
struct Poly {
    int nv=0,nf=0,ne=0;
    V x[NV]; Face f[NF]; int indices[6*NF];
    int vertex(V v){assert(nv<NV); x[nv]=v;return nv++;}
    void face(V h,const int *ids,int m){
        if(m<3)return;
        assert(nf<NF && ne+m<=6*NF);
        f[nf++]={h,ne,m};
        std::copy_n(ids,m,indices+ne);
        ne+=m;
    }
    void orthant(int mask){
        for(int i=0;i<4;i++){
            V a{}; a[i]=i && (mask&(1<<(i-1))) ? -1:1;
            vertex(a);
            int v[]={(i+1)%4,(i+2)%4,(i+3)%4};
            face(a,v,3);
        }
    }
};
struct Stats {
    double ops=0,ncut=0,nleaf=0,nwin=0,nface=0,nedge=0,nsplit=0;
    double slim=0,negative=0,missing=0,all=0,dark=0,used=0;
    double relu[3]={}, ranked[3]={}, contribution[4]={};
    void save(double *o) const {
        double row[]={ops,ncut,nleaf,nwin,nface,nedge,nsplit,slim,negative,missing,all,dark,used,
                      relu[0],relu[1],relu[2],ranked[0],ranked[1],ranked[2],
                      contribution[0],contribution[1],contribution[2],contribution[3]};
        std::copy(std::begin(row),std::end(row),o);
    }
};

// Triangular positive cones become convex polyhedra on each L1 face.
// Return +1 or -1 if no split is needed, 0 if both children were written.
int cut(const Poly &p,V v,Poly &a,Poly *b,Stats &s,double eps){
    double val[NV];
    int sign[NV],pos=0,neg=0;
    double len=norm(v), tol=eps*len;
    s.ncut++; s.ops+=18+7*p.nv;
    for(int i=0;i<p.nv;i++){
        double z=dot(p.x[i],v);
        sign[i]=(z>tol)-(z< -tol);
        pos+=sign[i]>0; neg+=sign[i]<0;
        val[i]=z;
    }
    if(!neg)return 1;
    if(!pos)return -1;
    s.nsplit++;
    int ia[NV],ib[NV],ka[NV],kb[NV],m=0;
    // Every cap vertex belongs to both children. Share each edge intersection.
    for(int i=0;i<p.nv;i++){
        if(sign[i]>=0) ia[i]=a.vertex(p.x[i]);
        if(b && sign[i]<=0) ib[i]=b->vertex(p.x[i]);
        if(!sign[i]){
            ka[m]=ia[i]; if(b)kb[m]=ib[i]; m++;
        }
    }
    int key[NV],k0=m;
    for(int f=0;f<p.nf;f++){
        auto t=p.f[f];
        const int *ids=p.indices+t.start;
        int ap[NV],an[NV],cp=0,cn=0;
        int i=ids[t.size-1];
        for(int j=0;j<t.size;j++){
            int l=ids[j];
            if(sign[i]*sign[l]<0){
                int token=std::min(i,l)*NV+std::max(i,l), k=k0;
                while(k<m && key[k]!=token)k++;
                if(k==m){
                    V x=(1/(val[i]-val[l]))*(val[i]*p.x[l]-val[l]*p.x[i]);
                    ka[m]=a.vertex(x); if(b)kb[m]=b->vertex(x);
                    key[m++]=token;
                }
                ap[cp++]=ka[k]; if(b)an[cn++]=kb[k];
            }
            if(sign[l]>=0)ap[cp++]=ia[l];
            if(b && sign[l]<=0)an[cn++]=ib[l];
            i=l;
        }
        a.face(t.normal,ap,cp);
        if(b)b->face(t.normal,an,cn);
    }
    assert(m>=3);
    // In the cut plane two farthest residuals give stable polar coordinates.
    V c{},u{},w{};
    for(int j=0;j<m;j++)c=c+a.x[ka[j]];
    c=(1./m)*c;
    for(int j=0;j<m;j++){
        V z=a.x[ka[j]]-c;
        if(dot(z,z)>dot(u,u))u=z;
    }
    u=unit(u);
    for(int j=0;j<m;j++){
        V z=a.x[ka[j]]-c;
        z=z-dot(z,u)*u;
        if(dot(z,z)>dot(w,w))w=z;
    }
    if(dot(w,w)<1e-26)s.slim++;
    w=unit(w);
    double ang[NV];
    int order[NV],ap[NV],an[NV];
    for(int j=0;j<m;j++){
        V z=a.x[ka[j]]-c;
        ang[j]=std::atan2(dot(z,w),dot(z,u));
        order[j]=j;
    }
    std::sort(order,order+m,[&](int i,int j){return ang[i]<ang[j];});
    for(int j=0;j<m;j++){
        ap[j]=ka[order[j]];
        if(b)an[j]=kb[order[j]];
    }
    v=(1/len)*v;
    a.face(v,ap,m);
    if(b)b->face(-1*v,an,m);
    s.ops+=104+8*p.nv+8*p.ne+125*m+2*m*m;
    return 0;
}

// M_j = integral r^j over a spherical polygon, r = first coordinate.
// Green on S² reduces M_j to M_{j-2} and edge moments, then Green on S¹.
double facet(const V *x,const int *id,int n,V normal,const double *coef,int k,Stats &s){
    V center{};
    for(int j=0;j<n;j++)center=center+x[id[j]];
    double M[K+1]={};
    V a=x[id[n-1]], origin=x[id[0]];
    for(int j=0;j<n;j++){
        V b=x[id[j]], diff=b-a;
        V inward=cross(normal,a,diff);
        double sinlen=norm(inward);
        if(sinlen==0){a=b; continue;}
        if(j>=2)M[0]+=2*std::atan2(std::abs(dot(inward,origin-a)),1+dot(a,b)+dot(origin,a+b));
        double step=(dot(inward,center-n*a)<0?-1:1)*inward[0]/sinlen;
        double omc=.5*dot(diff,diff);
        double ta=(diff[0]+omc*a[0])/sinlen, tb=(-diff[0]+omc*b[0])/sinlen;
        double rho2=a[0]*a[0]+ta*ta, pa=1,pb=1;
        double e[2]={std::atan2(sinlen,1-omc),0};
        for(int l=0;l<k;l++){
            if(l){
                e[l%2]=((l-1)*rho2*e[l%2]+pa*ta+pb*tb)/l;
                pa*=a[0];pb*=b[0];
            }
            M[l+1]+=step*e[l%2];
        }
        a=b;
    }
    double total=M[0]*coef[0], scale=1-normal[0]*normal[0];
    for(int l=1;l<=k;l++){
        M[l]=(M[l]+(l>=2?(l-1)*scale*M[l-2]:0))/(l+1);
        total+=coef[l]*M[l];
    }
    s.nface++;s.nedge+=n;s.ops+=24+11*k+n*(175+14*k);
    return normal[0]*total;
}

double mass(const Poly &p,const double *coef,int k,Stats &s,int omit){
    V q[NV]; double sum=0;
    for(int i=0;i<p.nv;i++)q[i]=unit(p.x[i]);
    s.ops+=24*p.nv+8+4*p.nf;
    for(int j=0;j<p.nf;j++){
        auto f=p.f[j];
        if(f.normal[0]!=0 && !(omit && f.normal[0]==1))
            sum+=facet(q,p.indices+f.start,f.size,f.normal,coef,k,s);
    }
    return sum/(pi*pi);
}

struct Solver {
    int d,n,k,audit;
    const double *wi,*wh,*wo,*coef;
    double eps;
    Stats s{};
    V x[16]{},h[4][16]{},g[3][16]{};
    double acc=0;
    void score(const Poly &p,int y){
        s.nleaf++;
        if(audit)s.all+=mass(p,coef,k,s,0);
        Poly q[2]; int slot=0;
        const Poly *piece=&p;
        bool empty=true;
        for(int j=0;j<d;j++) if(h[3][j]!=V{}){empty=false;break;}
        if(empty)s.dark++;
        for(int i=0;i<n;i++) if(i!=y){
            V margin{};
            for(int j=0;j<d;j++)margin=margin+(wo[y*d+j]-wo[i*d+j])*h[3][j];
            s.ops+=5*d+5;
            if(margin==V{}){
                if(i<y)return;
                continue;
            }
            q[slot].nv=q[slot].nf=q[slot].ne=0;
            int side=cut(*piece,margin,q[slot],nullptr,s,eps);
            if(side<0)return;
            if(!side){piece=&q[slot];slot^=1;}
        }
        s.nwin++;
        double m=mass(*piece,coef,k,s,0);
        if(m<0)s.negative-=m;
        s.contribution[y<n-3?0:y-(n-4)]+=m;
        acc+=m;
    }
    void next(const Poly &p,int t,int first,int second){
        if(t)s.ranked[t-1]++;
        if(t==3)return score(p,second);
        for(int i=0;i<d;i++){
            V v{};
            for(int j=0;j<d;j++)v=v+wh[i*d+j]*h[t][j];
            v[t+1]=wi[i];
            g[t][i]=v;
        }
        s.ops+=4*d*d+d;
        gate(p,t,0,first,second);
    }
    void rank(const Poly &p,int t,int first,int second){
        s.relu[t]++;
        int i=n-3+t;
        Poly a,b;
        int side=cut(p,x[i]-x[first],a,&b,s,eps);
        if(side>=0)next(side?p:a,t+1,i,first);
        if(side>0)return;
        const Poly &q=side?p:b;
        if(second<0)return next(q,t+1,first,i);
        Poly e,f;
        int low=cut(q,x[i]-x[second],e,&f,s,eps);
        if(low>=0)next(low?q:e,t+1,first,i);
        if(low<=0)next(low?q:f,t+1,first,second);
    }
    void gate(const Poly &p,int t,int i,int first,int second){
        if(i==d)return rank(p,t,first,second);
        Poly a,b;
        int side=cut(p,g[t][i],a,&b,s,eps);
        if(side>=0){
            h[t+1][i]=g[t][i];
            gate(side?p:a,t,i+1,first,second);
        }
        if(side<=0){
            h[t+1][i]={};
            gate(side?p:b,t,i+1,first,second);
        }
    }
    void run(const double *prefix){
        int first=-1,second=-1;
        for(int t=0;t<n-3;t++){
            x[t][0]=prefix[t];
            if(first<0||prefix[t]>prefix[first]){second=first; first=t;}
            else if(second<0||prefix[t]>prefix[second])second=t;
            double y[16];
            for(int i=0;i<d;i++){
                double z=wi[i]*prefix[t];
                for(int j=0;j<d;j++)z+=wh[i*d+j]*h[0][j][0];
                y[i]=std::max(z,0.);
            }
            for(int i=0;i<d;i++)h[0][i][0]=y[i];
        }
        s.ops+=128+(n-3)*(d*(d+3)+6);
        for(int j=0;j<3;j++)x[n-3+j][j+1]=1;
        for(int b=0;b<8;b++){
            Poly p;
            p.orthant(b);
            next(p,0,first,second);
        }
    }
};
}

extern "C" void solve(int count,int n,int d,const double *weights,const double *prefix,
                      int k,const double *coef,int audit,double eps,double *out){
    assert(k<=K && n>=4 && n<=16 && d<=16);
    for(int i=0;i<count;i++){
        Solver f{d,n,k,audit,weights,weights+d,weights+d+d*d,coef,eps};
        f.run(prefix+(n-3)*i);
        out[24*i]=f.acc;
        f.s.save(out+24*i+1);
    }
}
