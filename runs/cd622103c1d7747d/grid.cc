#include "line.h"
#include "place.cc"
#ifndef SCALAR
#include "vect.h"
#endif

namespace {
inline int cell(const Pos &v,int up,bool conditional){
    int a=std::min(v[0],v[1]),b=std::max(v[0],v[1]);
    return 1000*up+(conditional?100*v[2]+10*a+b:0);
}
void make_line(const Pos &p,bool up,const double *u,Line &g){
    Face &f=g.f;
    double t=third(u[0]), m=(1-t)*(up ? std::sqrt(u[1]) : u[1]), q=up?m:1-t;
    double s=-normal(q), solo=up?normal(t):-normal(m), top=up?s:solo;
    f.x[p[0]]=f.x[p[1]]=s; f.x[p[2]]=solo;
    int n=2;
    for(int k=0;k<10;k++) if(k!=p[0] && k!=p[1] && k!=p[2])
        f.x[k]=normal(t*u[n++]);
    f.a=p[0];f.b=p[1];f.c=p[2];f.up=up;
    double z=(2*top+s)/std::sqrt(10.), e=std::erfc(z);
    double scale=3*std::sqrt(M_PI/10)*std::exp(z*z)*e;
    g.z=z;g.inv=1/e;g.scale=scale;
    g.weight=scale*std::exp(-.5*s*s)/(std::sqrt(2*M_PI)*q);
}
}
extern "C" void construct(int m,unsigned seed,int conditional,Line *grid){
    Order order{seed};
    int n=45*m,L=30*m,base=std::min(360,n);
    std::vector<Pos> p(n);
    roles(m,order,p.data());
    int count[2000]={},offset[2001]={};
    std::vector<int> cells(n),ix(n),shuffle(n);
    for(int h=0;h<n;h++)
        count[cells[h]=cell(p[h],h>=L,conditional)]++;
    for(int i=0;i<2000;i++)offset[i+1]=offset[i]+count[i];
    for(int h=0;h<n;h++) ix[offset[cells[h]+1]-count[cells[h]]--]=h;
    std::vector<double> u(9*n+8,.5);
    for(int i=0;i<2000;i++){
        int *vs=ix.data()+offset[i],len=offset[i+1]-offset[i];
        if(!len)continue;
        double scale=1./len;
        for(int k=0;k<9;k++){
            for(int j=len;j>0;j--){
                uint64_t x=order.next();
                int b=((x>>32)*j)>>32;
                u[n*k+vs[b]]=((j-1)+(uint32_t(x)+.5)*0x1p-32)*scale;
                std::swap(vs[b],vs[j-1]);
            }
        }
    }
    std::iota(shuffle.begin(),shuffle.end(),0);
    for(int j=0;j<n;j+=base){
        order.permute(shuffle.data()+2*j/3,2*base/3);
        order.permute(shuffle.data()+L+j/3,base/3);
    }
    for(int j=0;j<n;j++){
        bool up=j%3==2;
        int t=shuffle[up ? L+j/3 : j-j/3];
#ifdef SCALAR
        double v[9];
        for(int k=0;k<9;k++)v[k]=u[n*k+t];
        make_line(p[t],up,v,grid[j]);
#else
        ix[t]=j;
#endif
    }
#ifndef SCALAR
    convert(u.data(),n,L,grid,p.data(),ix.data());
#endif
}
