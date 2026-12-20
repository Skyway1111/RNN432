#include "rules.hpp"
// One exact reduced network over [-T,T]^2. Include a gate whenever it could switch.
struct Box {
    int n9,n10,f9,f10,i9[D],i10[D];
    double b[D],m[D],p[C][D+3];

    void make(const Net& w,const double* d,double T,bool interval) {
        n9=n10=f9=f10=0;
        int active=0;
        for(int j=0;j<D;j++) {
            double v=T*std::abs(w.a[j]);
            if(d[j]>=v) {active|=1<<j; f9++;}
            else if(d[j]>-v) i9[n9++]=j;
        }
        double lo[D],hi[D];
        for(int i=0;i<D;i++) {
            b[i]=m[i]=0;
            for(int bits=active;bits;bits&=bits-1) {
                int j=first(bits);
                b[i]+=w.r[i][j]*d[j];
                m[i]+=w.r[i][j]*w.a[j];
            }
            if(interval) {
                lo[i]=b[i]-T*std::abs(m[i]);
                hi[i]=b[i]+T*std::abs(m[i]);
                for(int e=0;e<n9;e++) {
                    int j=i9[e];
                    double v=w.r[i][j]*(d[j]+T*std::abs(w.a[j]));
                    lo[i]+=min(0.,v); hi[i]+=max(0.,v);
                }
            } else {lo[i]=INF;hi[i]=-INF;}
        }
        if(!interval) for(int step=-2;step<n9;step++) {
            double x=step<0?(step==-2?-T:T):-d[i9[step]]/w.a[i9[step]];
            double h[D];
            for(int e=0;e<n9;e++) h[e]=relu(d[i9[e]]+w.a[i9[e]]*x);
            for(int i=0;i<D;i++) {
                double v=b[i]+m[i]*x;
                for(int e=0;e<n9;e++) v+=w.r[i][i9[e]]*h[e];
                lo[i]=min(lo[i],v); hi[i]=max(hi[i],v);
            }
        }
        for(auto& row:p) std::fill(row,row+3+n9,0.);
        for(int i=0;i<D;i++) {
            double v=T*std::abs(w.a[i]);
            if(lo[i]>=v) {
                f10++;
                for(int j=0;j<C;j++) {
                    double u=w.o[j][i];
                    p[j][0]+=u*b[i]; p[j][1]+=u*m[i]; p[j][2]+=u*w.a[i];
                    for(int e=0;e<n9;e++) p[j][3+e]+=u*w.r[i][i9[e]];
                }
            } else if(hi[i]>-v) i10[n10++]=i;
        }
    }
    int query(const Net& w,const double* d,double x,double z) const {
        double y[D],r[D];
        for(int e=0;e<n9;e++) y[e]=relu(d[i9[e]]+w.a[i9[e]]*x);
        for(int k=0;k<n10;k++) {
            int i=i10[k];
            double v=b[i]+m[i]*x+w.a[i]*z;
            for(int e=0;e<n9;e++) v+=w.r[i][i9[e]]*y[e];
            r[k]=relu(v);
        }
        double s[C];
        for(int j=0;j<C;j++) {
            double v=p[j][0]+p[j][1]*x+p[j][2]*z;
            for(int e=0;e<n9;e++) v+=p[j][3+e]*y[e];
            for(int k=0;k<n10;k++) v+=w.o[j][i10[k]]*r[k];
            s[j]=v;
        }
        return std::max_element(s,s+C)-s;
    }
};

inline Rule central(const Net& w,const double* d,double T) {
    Rule out;
    int on=0,live=0;
    for(int j=0;j<D;j++) {
        double v=T*std::abs(w.a[j]);
        if(d[j]>=v) on|=1<<j;
        else if(d[j]>-v) live|=1<<j;
    }
    out.n=1;
    out.side[0]={INF,on,live};
    return out;
}
extern "C" void projectbox(int n,int T,int interval,const Net& w,const double* d,const double* b,
                           const double* u,int* y) {
    for(int row=0;row<n;row++,d+=D,b+=D,u+=2,y+=8) {
        Box p;
        p.make(w,d,T,interval);
        Rule one=central(w,b,T);
        y[0]=p.query(w,d,u[0],u[1]); y[1]=forecast(w,b,one,u[1]);
        y[2]=p.n9;y[3]=p.n10; y[4]=p.f9;y[5]=p.f10;
        y[6]=__builtin_popcount(one.side[0].live);
        y[7]=__builtin_popcount(one.side[0].on);
    }
}
inline int stock(const Net& w,const double* d,double x,double z) {
    double h[D],score[C]={};
    for(int i=0;i<D;i++) h[i]=relu(d[i]+w.a[i]*x);
    for(int i=0;i<D;i++) {
        double v=w.a[i]*z;
        for(int j=0;j<D;j++) v+=w.r[i][j]*h[j];
        for(int j=0;j<C;j++) score[j]+=w.o[j][i]*relu(v);
    }
    return std::max_element(score,score+C)-score;
}
static_assert(sizeof(Box)<=2048);
extern "C" void boxbench(int n,int T,int mode,int k,const Net& w,const double* d,const double* x,
                          int* y,Box* saved) {
    for(int i=0;i<n;i++,d+=D) {
        if(mode==0) {
            for(int j=0;j<k;j++,x+=2) *y++=stock(w,d,x[0],x[1]);
        } else if(mode==1) saved[i].make(w,d,T,false);
        else {
            Box temp;
            if(mode==2) temp.make(w,d,T,false);
            if(mode==4) temp.make(w,d,T,true);
            const Box& p=mode==3?saved[i]:temp;
            for(int j=0;j<k;j++,x+=2) *y++=p.query(w,d,x[0],x[1]);
        }
    }
}
