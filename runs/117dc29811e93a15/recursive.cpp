// Independent all-input solver. Work inside an orthant and recurse on its faces.
// Each face carries the unit projection of the same positive pole.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
constexpr int N=8, MAXK=24;
using U=uint64_t;
using V=std::array<double,N>;
using Ids=std::vector<int>;
using M=std::array<double,MAXK+1>;

V operator+(V a,V b){for(int i=0;i<N;i++)a[i]+=b[i];return a;}
V operator-(V a,V b){for(int i=0;i<N;i++)a[i]-=b[i];return a;}
V operator*(double s,V a){for(double &x:a)x*=s;return a;}
double dot(V a,V b){double v=0;for(int i=0;i<N;i++)v+=a[i]*b[i];return v;}
double norm(V a){return std::sqrt(dot(a,a));}
V unit(V a){return (1/norm(a))*a;}
U low(U x){return x&(-x);}
int bits(U x){return __builtin_popcountll(x);}
int index(U b){return __builtin_ctzll(b);}

struct Vertex {V x; U active;};
struct Cell{
    std::vector<Vertex> points;
    std::vector<V> planes;
};
struct Moments{M value{},err{};};
struct Reader{
    int n,d,k;
    const double *w,*co,*eps;
    double tol;
    double ops=0, splits=0, leaves=0, wins=0, lost=0, bad=0, faces[9]{};
    double sum=0, bound=0;
    V pole{},matrix[N][16]{},pre[N][16]{},eye[N]{},axes[N]{};
    int audit=0;
    struct Entry{U key=0; int epoch=-1; Moments s;};
    Entry cache[512]{};
    int epoch=0; double reused=0;
    Entry &memo(U key){return cache[(key*11400714819323198485ull)>>55];}
    double check=0;

    // Two vertices form an edge iff their common active faces contain no third vertex.
    int cut(const Cell& p,V h,Cell& a,Cell* b=nullptr){
        int count=int(p.points.size());
        std::vector<int> pos,neg;
        std::vector<double> z(count);
        double length=norm(h);
        ops+=28+count*(N+5);
        for(int i=0;i<count;i++){
            z[i]=dot(p.points[i].x,h);
            if(z[i]>tol*length)pos.push_back(i);
            if(z[i]<-tol*length)neg.push_back(i);
        }
        if(neg.empty())return 1;
        if(pos.empty())return -1;
        splits++;
        assert(p.planes.size()<64);
        U bit=U(1)<<p.planes.size();
        a.planes=p.planes;
        a.planes.push_back((1/length)*h);
        if(b){b->planes=p.planes;b->planes.push_back((-1/length)*h);}
        for(int i=0;i<count;i++){
            Vertex v=p.points[i];
            if(std::abs(z[i])<=tol*length)v.active|=bit;
            if(z[i]>=-tol*length)a.points.push_back(v);
            if(b && z[i]<=tol*length)b->points.push_back(v);
        }
        for(int i:pos)for(int j:neg){
            U both=p.points[i].active&p.points[j].active;
            ops+=4;
            if(bits(both)<n-2)continue;
            bool edge=true;
            for(int l=0;l<count;l++)if(l!=i && l!=j && (p.points[l].active&both)==both){edge=false;break;}
            ops+=count*4;
            if(!edge)continue;
            V v=(1/(z[i]-z[j]))*(z[i]*p.points[j].x-z[j]*p.points[i].x);
            a.points.push_back({v,both|bit});
            if(b)b->points.push_back({v,both|bit});
            ops+=4*N+8;
        }
        ops+=3*count+70;
        assert(int(a.points.size())>=n && (!b || int(b->points.size())>=n));
        return 0;
    }

    Moments arc(V a,V b,V axis,double sine,double omc){
        Moments r;
        double y=dot(axis,a),z=dot(axis,b),pa=1,pb=1;
        double ta=((z-y)+omc*y)/sine, tb=((y-z)+omc*z)/sine;
        if(audit&4){ta=(z-(1-omc)*y)/sine;tb=(y-(1-omc)*z)/sine;}
        r.value[0]=std::atan2(sine,1-omc);
        for(int j=1;j<=k;j++){
            r.value[j]=((j>1?(j-1)*r.value[j-2]:0)+ta*pa+tb*pb)/j;
            pa*=y;pb*=z;
        }
        ops+=80+12*k;
        return r;
    }

    // Compute moments of the projected pole on a face of linear dimension m.
    Moments moments(const Cell &p,const Ids &ids,int m,V axis){
        faces[m]++;
        Moments r;
        U common=~U(0), any=0;
        V center{};
        for(int i:ids){
            common&=p.points[i].active;
            any|=p.points[i].active;
            if(m==3)center=center+p.points[i].x;
        }
        if(m==3)center=unit(center);
        ops+=48+14*ids.size();
        // Facets are maximal proper intersections with a supporting plane.
        for(U mask=any&~common;mask;mask-=low(mask)){
            U flag=low(mask),extra=~U(0);
            Ids sub;
            for(int i:ids)if(p.points[i].active&flag){
                sub.push_back(i);extra&=p.points[i].active;
            }
            ops+=6*ids.size()+8;
            if(int(sub.size())<m-1)continue;
            extra&=~common;
            if(low(extra)!=flag)continue;
            if(extra!=flag){
                bool redundant=false;
                for(int i:ids)if((p.points[i].active&extra) && !(p.points[i].active&flag)){
                    redundant=true;break;
                }
                ops+=5*ids.size();
                if(redundant)continue;
            }
            // Normalized projection onto the span of this face is path independent.
            U key=common|extra;
            Entry &entry=memo(key);
            bool hit=!(audit&2) && entry.key==key && entry.epoch==epoch;
            ops+=9;
            V h=p.planes[index(flag)];
            for(int pass=0;pass<2;pass++)for(int j=n;j>m;j--)h=h-dot(h,axes[j-1])*axes[j-1];
            V normal=unit(h);
            axes[m-1]=normal;
            double beta=dot(axis,normal);
            V proj=axis-beta*normal;
            double rho=norm(proj);
            assert(rho>.30);
            V child=(1/rho)*proj;
            Moments s;
            ops+=125+4*N*(n-m);
            if(m==3){
                assert(sub.size()==2);
                V a=p.points[sub[0]].x,b=p.points[sub[1]].x;
                double omc=.5*dot(a-b,a-b),sin=std::sqrt(omc*(2-omc));
                if(!sin){bad++;continue;}
                r.value[0]+=2*std::atan2(std::abs(dot(center,normal))*sin,2-omc+dot(center,a+b));
                if(!hit){s=arc(a,b,child,sin,omc);faces[2]++;}
                ops+=100;
            }else if(!hit)s=moments(p,sub,m-1,child);
            if(hit){s=entry.s;reused++;}
            else if(!(audit&2))entry={key,epoch,s};
            double mult=beta;
            for(int j=0;j<=k;j++){
                double t=mult*s.value[j],e=std::abs(mult)*s.err[j];
                if(m>=4){
                    double f=co[m*(k+1)+j];
                    r.value[0]+=f*t;
                    r.err[0]+=std::abs(f)*e;
                }
                if(j<k){r.value[j+1]+=t;r.err[j+1]+=e;}
                mult*=rho;
            }
            ops+=11*(k+1);
        }
        if(m>=4)r.err[0]=(r.err[0]+eps[m]*std::abs(r.value[0]))/(1-eps[m]);
        for(int j=1;j<=k;j++){
            r.value[j]=(r.value[j]+(j>=2?(j-1)*r.value[j-2]:0))/(m+j-2);
            r.err[j]=(r.err[j]+(j>=2?(j-1)*r.err[j-2]:0))/(m+j-2);
        }
        ops+=14*k+12;
        return r;
    }

    Moments measure(const Cell &input){
        epoch++;
        Cell p=input;
        Ids ids(p.points.size());
        std::iota(ids.begin(),ids.end(),0);
        for(auto &v:p.points)v.x=unit(v.x);
        ops+=p.points.size()*38;
        return moments(p,ids,n,pole);
    }

    void read(const Cell &p,int y){
        leaves++;
        if(audit&1)check+=measure(p).value[0];
        Cell q[2];
        const Cell *winners=&p;
        int slot=0;
        const double *out=w+d+d*d;
        for(int i=0;i<n;i++)if(i!=y){
            V v{};
            for(int j=0;j<d;j++)v=v+(out[y*d+j]-out[i*d+j])*matrix[n-1][j];
            ops+=d*(N+1)+8;
            if(v==V{}){
                if(i<y)return;
            }else{
                q[slot].points.clear();
                int side=cut(*winners,v,q[slot]);
                if(side<0)return;
                if(!side){winners=&q[slot];slot^=1;}
            }
        }
        wins++;
        auto r=measure(*winners);
        sum+=r.value[0];bound+=r.err[0];
        if(r.value[0]<0)lost-=r.value[0];
    }

    void layer(const Cell &p,int t,int top,int second){
        if(t==n)return read(p,second);
        for(int i=0;i<d;i++){
            V z=w[i]*eye[t];
            if(t)for(int q=0;q<d;q++)z=z+w[d+i*d+q]*matrix[t-1][q];
            pre[t][i]=z;
        }
        ops+=(d*d*t+d)*N;
        gate(p,t,0,top,second);
    }

    void gate(const Cell &p,int t,int i,int top,int second){
        Cell a,b;
        if(i==d){
            if(!t)return layer(p,t+1,t,-1);
            int side=cut(p,eye[t]-eye[top],a,&b);
            if(side>=0)layer(side?p:a,t+1,t,top);
            if(side>0)return;
            const Cell &z=side?p:b;
            if(second<0)return layer(z,t+1,top,t);
            Cell c,e;
            int cmp=cut(z,eye[t]-eye[second],c,&e);
            if(cmp>=0)layer(cmp?z:c,t+1,top,t);
            if(cmp<=0)layer(cmp?z:e,t+1,top,second);
            return;
        }
        V v=pre[t][i];
        int side=cut(p,v,a,&b);
        if(side>=0){
            matrix[t][i]=v;
            gate(side?p:a,t,i+1,top,second);
        }
        if(side<=0){
            matrix[t][i]={};
            gate(side?p:b,t,i+1,top,second);
        }
    }

    void run(int only){
        for(int i=0;i<n;i++)eye[i][i]=1;
        for(int b=0;b<(1<<n);b++){
            if(only>=0 && b!=only)continue;
            Cell p;
            for(int i=0;i<n;i++){
                double s=(b>>i)&1?-1:1;
                p.points.push_back({s*eye[i],((U(1)<<n)-1)^(U(1)<<i)});
                p.planes.push_back(s*eye[i]);
                pole[i]=s/std::sqrt(n);
            }
            layer(p,0,-1,-1);
        }
    }
};
}

extern "C" void recursive(int n,int d,int k,const double *w,const double *co,const double *eps,
                          int audit,int only,double tol,double *out){
    assert(n>=3 && n<=N && d<=16 && k<=MAXK);
    Reader r{n,d,k,w,co,eps,tol};
    r.audit=audit;
    r.run(only);
    double scale=2*std::pow(std::acos(-1.),.5*n)/std::tgamma(.5*n);
    double stats[]={r.sum/scale,r.bound/scale,r.ops,r.leaves,r.wins,r.splits,r.lost/scale,
                    r.bad,r.check/scale,r.faces[2],r.faces[3],r.faces[4],r.faces[5],r.faces[6],r.reused};
    std::copy(std::begin(stats),std::end(stats),out);
}
