// Simultaneously clip two networks on the sphere, or expose one network's winning arcs.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
using V = std::array<double,3>;
using Layer = std::array<V,4>;
constexpr double pi=3.14159265358979323846;
V operator+(V a,V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
V operator-(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
V operator*(double s,V a) { return {s*a[0],s*a[1],s*a[2]}; }
double dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
V cross(V a,V b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
double norm(V a) { return std::sqrt(dot(a,a)); }
V unit(V a) { return (1/norm(a))*a; }

struct Poly {
    int n=0;
    V x[36]; // 3 vertices + at most 2(12+2) clips
    double mass() const {
        if (n<3) return 0;
        V a=unit(x[0]), b=unit(x[1]);
        double area=0;
        for (int j=2;j<n;j++) {
            V c=unit(x[j]);
            area+=std::atan2(dot(a,cross(b-a,c-a)),1+dot(a,b+c)+dot(b,c));
            b=c;
        }
        return std::abs(area)/(2*pi);
    }

    Poly keep(V q) const {
        Poly p;
        if (n<3) return p;
        V a=x[n-1];
        double u=dot(a,q);
        for(int i=0;i<n;i++) {
            V b=x[i]; double v=dot(b,q);
            if ((u<0 && v>0) || (v<0 && u>0)) p.x[p.n++]=(1/(u-v))*(u*b-v*a);
            if(v>=0) p.x[p.n++]=b;
            a=b;u=v;
        }
        return p;
    }

    // Only proper cuts count. A score equation on a dead-region edge is not a score crossing.
    bool arc(V q,V &left,V &right) const {
        if(n<3) return false;
        double hi=0,lo=0;
        V a=x[n-1], h[36];
        int k=0;
        double u=dot(a,q);
        for(int i=0;i<n;i++) {
            V b=x[i]; double v=dot(b,q);
            if ((u<0 && v>0) || (v<0 && u>0)) h[k++]=unit((1/(u-v))*(u*b-v*a));
            if(v==0) h[k++]=unit(b);
            hi=std::max(hi,v);lo=std::min(lo,v);
            a=b;u=v;
        }
        double tol=norm(q)*1.e-13;
        if(hi<=tol || lo>=-tol || k<2) return false;
        double gap=0;
        for(int i=0;i<k;i++) for(int j=i+1;j<k;j++) {
            double d=norm(h[i]-h[j]);
            if(d>gap) { left=h[i];right=h[j];gap=d; }
        }
        return gap>1.e-13;
    }
};

struct Cut {
    const double *w;
    Layer h[4]{};
    bool live[3][4]{};
    V pre(int t,int i) const {
        V v{};
        for(int j=0;j<4;j++) v=v+w[4+4*i+j]*h[t][j];
        v[t]+=w[i];
        return v;
    }
    void logits(V *z) const {
        for(int i=0;i<3;i++) for(int j=0;j<4;j++)
            z[i]=z[i]+w[20+4*i+j]*h[3][j];
    }
    void row(V x,int a,int b,int gate,double *g) const {
        double back[4];
        for(int i=0;i<4;i++) {
            if(gate>=0) back[i]=-(gate==i);
            else {
                g[20+4*a+i]=dot(x,h[3][i]);
                g[20+4*b+i]=-g[20+4*a+i];
                back[i]=w[20+4*a+i]-w[20+4*b+i];
            }
        }
        for(int t=2;t>=0;t--) {
            double prev[4]{};
            for(int i=0;i<4;i++) if((t==2 && gate>=0) || live[t][i]) {
                g[i]+=back[i]*x[t];
                for(int j=0;j<4;j++) {
                    g[4+4*i+j]+=back[i]*dot(x,h[t][j]);
                    prev[j]+=w[4+4*i+j]*back[i];
                }
            }
            std::copy_n(prev,4,back);
        }
    }
};

struct Walker {
    Cut net[2];
    int capacity, y, count=0, first=0, atom=0;
    double *out;

    void emit(const Poly &p,V q,int a,int b,int gate=-1) {
        V u,v;
        if(!p.arc(q,u,v)) return;
        V mid=unit(u+v),tan=unit(v-u);
        double half=.5*std::atan2(norm(cross(u,v)),dot(u,v));
        constexpr double node[]={.1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
        constexpr double wt[]={.3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
        for(int i=0;i<4;i++) for(int s:{-1,1}) {
            if(count++>=capacity) continue;
            double *row=out+38*(count-1);
            double t=s*half*node[i];
            V x=std::cos(t)*mid+std::sin(t)*tan;
            row[0]=a+b-1+3*(gate>=0); row[1]=y;
            row[2]=half*wt[i]/(4*pi*norm(q));
            std::copy_n(x.begin(),3,row+3);
            net[0].row(x,a,b,gate,row+6);
        }
    }

    void zero_edges(const Poly &p) {
        auto &m=net[0];
        if(m.h[2]==Layer{}) return;
        V pre[4];
        for(int i=0;i<4;i++) pre[i]=m.pre(2,i);
        for(int i=0;i<4;i++) {
            int best=0;
            for(int k=1;k<3;k++) if(m.w[20+4*k+i]>m.w[20+4*best+i]) best=k;
            if(!best) continue;
            Poly face=p;
            for(int j=0;j<4;j++) if(i!=j) face=face.keep(-1*pre[j]);
            emit(face,-1*pre[i],0,best,i);
        }
    }

    void visit(const Poly &p,int k,int step) {
        auto &m=net[k];
        if(capacity && step==8) zero_edges(p);
        if(step<12) {
            int t=step/4,i=step%4;
            V q=m.pre(t,i);
            double hi=0,lo=0;
            for(int j=0;j<p.n;j++) {
                double v=dot(q,p.x[j]);
                hi=std::max(hi,v); lo=std::min(lo,v);
            }
            if(hi>0) {
                m.h[t+1][i]=q; m.live[t][i]=true;
                if(lo>=0) visit(p,k,step+1);
                else { auto plus=p.keep(q); if(plus.n>=3) visit(plus,k,step+1); }
            }
            if(lo<0 || hi==0) {
                m.h[t+1][i]={}; m.live[t][i]=false;
                if(hi==0) visit(p,k,step+1);
                else { auto minus=p.keep(-1*q); if(minus.n>=3) visit(minus,k,step+1); }
            }
            return;
        }
        V z[3]{};
        m.logits(z);
        if(capacity) {
            for(int a=0;a<3;a++) for(int b=a+1;b<3;b++)
                emit(p.keep(z[a]-z[3-a-b]),z[a]-z[b],a,b);
            return;
        }
        int active=0,last=0;
        for(int i=0;i<4;i++) if(m.h[3][i]!=V{}) { active++;last=i; }
        // Which fixed ray of final states? A singleton unit or a reset to zero at h2.
        int key=active==0 ? 1 : active==1 ? 2+last :
                m.h[2]==Layer{} ? 6+(m.h[3][last][2]>0) : 0;
        for(int a=0;a<3;a++) {
            Poly win=p;
            for(int b=0;b<3 && win.n>=3;b++) if(a!=b) {
                V v=z[a]-z[b];
                if(v!=V{}) win=win.keep(v);
                else if(b<a) win.n=0;
            }
            if(win.n<3) continue;
            if(!k) { first=a;atom=key;visit(win,1,0); }
            else {
                int region=atom==1 || key==1 ? 1 : atom==key ? key : 0;
                out[27*region+9*y+3*first+a]+=win.mass();
            }
        }
    }

    void run() {
        for(int c=0;c<3;c++) for(int j=1;j<=2;j++) for(int s:{-1,1}) {
            y=(c+j)%3;
            Poly p;
            for(int i=0;i<3;i++) {
                p.x[i][c]=s;
                p.x[i][y]=i>0?s:-s;
                p.x[i][3-c-y]=i>1?s:-s;
                p.n++;
            }
            visit(p,0,0);
        }
    }
};
}

extern "C" void pairs(int n,const double *a,const double *b,double *out) {
    for(int j=0;j<n;j++) {
        Walker v{{Cut{a+j*32},Cut{b+j*32}},0};
        v.out=out+216*j;
        v.run();
    }
}

extern "C" int edges(int cap,const double *w,double *out) {
    Walker v{{Cut{w}},cap};
    v.out=out;v.run();
    return v.count;
}
