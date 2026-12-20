// Independent check for n=4: integrate the first two arrivals' angle numerically.
// Remaining two arrivals and radius have density r/pi on S², r>=0.
#include <array>
#include <cmath>
#include <cassert>
#include <algorithm>

namespace {
using A = std::array<double,3>;
constexpr double tau=6.283185307179586476925286766559;
A add(A a,A b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
A sub(A a,A b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
A mul(double z,A a){return {z*a[0],z*a[1],z*a[2]};}
double dot(A a,A b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Polygon{
    int size=0;
    A x[48];
    void put(A a){assert(size<48); x[size++]=a;}
    // Keep an oriented spherical polygon, traversed with interior to the left.
    void trim(A u,double &cost){
        if(size<3){size=0;return;}
        cost+=size*7+8;
        A v[48];
        int m=0;
        A a=x[size-1]; double y=dot(a,u); bool plus=false;
        for(int j=0;j<size;j++){
            A b=x[j];double z=dot(b,u);
            if((z>0 && y<0)||(z<0 && y>0)){
                v[m++]=mul(1/(z-y),sub(mul(z,a),mul(y,b))); cost+=15;
            }
            if(z>=0)v[m++]=b;
            plus|=z>0; y=z;a=b;
        }
        size=plus&&m>=3?m:0;
        std::copy_n(v,size,x);
    }
    double moment(double &cost) const {
        A a=x[size-1];double m=0;
        cost+=65*size;
        for(int j=0;j<size;j++){
            A b=x[j];
            A u{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
            double s=std::sqrt(dot(u,u));
            if(s)m+=u[0]*std::atan2(s,dot(a,b))/s;
            a=b;
        }
        return m/tau;
    }
};

struct Integrator {
    const double *w;
    A x[4],h[3][4]{},pre[2][4]{};
    double cost=0,p=0;
    void terminal(const Polygon &poly,int y){
        Polygon a=poly;
        for(int i=0;i<4 && a.size;i++)if(y!=i){
            A v{};
            for(int j=0;j<4;j++)v=add(v,mul(w[20+4*y+j]-w[20+4*i+j],h[2][j]));
            cost+=22;
            if(v!=A{})a.trim(v,cost);
            else if(i<y)return;
        }
        if(a.size)p+=a.moment(cost);
    }
    void layer(const Polygon &poly,int t,int a,int b){
        if(t==2)return terminal(poly,b);
        for(int i=0;i<4;i++){
            A v{};
            for(int j=0;j<4;j++)v=add(v,mul(w[4+4*i+j],h[t][j]));
            v[t+1]=w[i];
            pre[t][i]=v;
        }
        cost+=52;
        gate(poly,t,0,a,b);
    }
    void gate(const Polygon &poly,int t,int i,int a,int b){
        if(i==4){
            int r=t+2;
            A up=sub(x[r],x[a]),mid=sub(x[r],x[b]);
            Polygon q=poly;
            q.trim(up,cost);
            if(q.size)layer(q,t+1,r,a);
            q=poly;
            q.trim(mul(-1,mid),cost);
            if(q.size)layer(q,t+1,a,b);
            q=poly;
            q.trim(mid,cost);
            q.trim(mul(-1,up),cost);
            if(q.size)layer(q,t+1,a,r);
            return;
        }
        A u=pre[t][i];
        bool active=false,off=false;
        for(int j=0;j<poly.size;j++){
            double z=dot(poly.x[j],u);
            active|=z>0;off|=z<0;
        }
        cost+=6*poly.size;
        if(active && off){
            Polygon q=poly;
            q.trim(u,cost);
            h[t+1][i]=u;
            if(q.size)gate(q,t,i+1,a,b);
            q=poly;
            q.trim(mul(-1,u),cost);
            h[t+1][i]={};
            if(q.size)gate(q,t,i+1,a,b);
        }else{
            h[t+1][i]=active?u:A{};
            gate(poly,t,i+1,a,b);
        }
    }
    void run(double angle){
        double a=std::cos(angle),b=std::sin(angle);
        x[0]={a,0,0};x[1]={b,0,0};x[2]={0,1,0};x[3]={0,0,1};
        for(int i=0;i<4;i++){
            double z=w[i]*b;
            for(int j=0;j<4;j++)z+=w[4+4*i+j]*std::max(w[j]*a,0.);
            h[0][i]={std::max(z,0.),0,0};
        }
        cost+=100;
        // Five vertices close the hemisphere without sign splits in either suffix.
        for(double u:{-1.,1.})for(double v:{-1.,1.}){
            Polygon q;
            q.put({1,0,0});
            q.put({0,u,0});q.put({0,0,v});
            if(u!=v)std::swap(q.x[1],q.x[2]);
            layer(q,0,a>b?0:1,a>b?1:0);
        }
    }
};
}

extern "C" void angular(int count,const double *w,const double *angles,double *out){
    for(int i=0;i<count;i++){
        Integrator f{};f.w=w;
        f.run(angles[i]); out[2*i]=f.p;out[2*i+1]=f.cost;
    }
}

// A strong, prepaid, warm point control for the d=n=4 solver.
extern "C" int hits4(int count,const double *w,const double *x){
    constexpr int B=64;
    int total=0;
    for(int r=0;r<count;r+=B){
        alignas(64) double h[2][4][B],best[B]={};
        alignas(64) int guess[B]={};
        for(int j=0;j<4;j++)for(int i=0;i<B;i++)h[0][j][i]=std::max(0.,w[j]*x[r+i]);
        for(int t=1;t<4;t++)for(int j=0;j<4;j++){
            const double *v=w+4+4*j;
            auto a=h[(t-1)%2];
            for(int i=0;i<B;i++){
                double p=v[0]*a[0][i]+v[1]*a[1][i]+v[2]*a[2][i]+v[3]*a[3][i];
                h[t%2][j][i]=std::max(0.,p+w[j]*x[count*t+r+i]);
            }
        }
        for(int j=0;j<4;j++){
            const double *v=w+20+4*j;
            for(int i=0;i<B;i++){
                double y=v[0]*h[1][0][i]+v[1]*h[1][1][i]+v[2]*h[1][2][i]+v[3]*h[1][3][i];
                if(!j || y>best[i]){guess[i]=j;best[i]=y;}
            }
        }
        for(int i=0;i<B;i++){
            double pred=x[count*guess[i]+r+i];
            total+=((x[r+i]>pred)+(x[count+r+i]>pred)+(x[2*count+r+i]>pred)+(x[3*count+r+i]>pred))==1;
        }
    }
    return total;
}
