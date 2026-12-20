// Project exact no-error gate regions at h8. No native readout or final inputs.
#include "suffix.hpp"
struct Bound { double c,m; bool lower; };
struct Edge { double row,sign,l,h,c,m; };
static_assert(sizeof(Edge)==6*sizeof(double));
struct Region {
    Bound b[D+1];
    int n=0;
    void add(bool lower,double c,double m) { b[n++]={c,m,lower}; }
    void edges(int row,double left,double right,Edge*& out,double& extra) const {
        bool upper=false;
        for(int i=0;i<n;i++) {
            double l=left,h=right;
            upper|=!b[i].lower;
            // The part of line i that satisfies every inequality lies on the boundary.
            for(int j=0;j<n && l<h;j++) if(i!=j) {
                double s=b[j].lower?1.:-1.;
                double m=s*(b[i].m-b[j].m),c=s*(b[i].c-b[j].c);
                if(m>0) l=max(l,-c/m);
                else if(m<0) h=min(h,-c/m);
                else if(c<0 || (c==0 && j<i && b[i].lower==b[j].lower)) h=l;
            }
            if(l<h) *out++={double(row),b[i].lower?-1.:1.,l,h,b[i].c,b[i].m};
        }
        if(!upper) extra+=cdf(right)-cdf(left);
    }
};
extern "C" int project2(int n,int mode,const Net& w,const double* d,Edge* edges,double* stat) {
    Edge* out=edges;
    for(int row=0;row<n;row++,d+=D,stat+=4) {
        Knots k(w,d);
        Rule r=split(k,best_cut(k));
        if(mode==2) r=pack(k,Sorted(k),6);
        if(mode==3) { r.n=1; r.side[0]={INF,0,ALL}; }
        stat[0]=risk(k,r,0).any;
        double start=-INF;
        for(int side=0;side<r.n;side++) {
            const Side& s=r.side[side];
            double cuts[D+2]={start,s.hi};
            int count=2;
            for(int bits=s.live;bits;bits&=bits-1) {
                double t=k.t[first(bits)];
                if(t>start && t<s.hi) cuts[count++]=t;
            }
            start=s.hi;
            std::sort(cuts,cuts+count);
            for(int gap=1;gap<count;gap++) {
                double lo=cuts[gap-1],hi=cuts[gap];
                if(lo>=hi) continue;
                Strip strip(r,k,midpoint(lo,hi));
                for(int bits=ALL^s.live;bits;bits&=bits-1) {
                    int i=first(bits);
                    if(!((k.positive^s.on)>>i&1)) lo=max(lo,k.t[i]);
                    else hi=min(hi,k.t[i]);
                }
                if(lo>=hi) continue;
                stat[2]+=cdf(hi)-cdf(lo);
                stat[3]+=1;
                double b[D],m[D];
                project(w,strip.on,d,b,m);
                int cut;
                Rule last=fixed(w,b,m,strip.lo,strip.hi,cut);
                for(int u=0;u<2;u++) {
                    const Side& end=last.side[u];
                    Region region;
                    if(mode==0) region.add(u,last.side[0].hi,0);
                    else region.add(u,-b[cut]/w.a[cut],-m[cut]/w.a[cut]);
                    for(int bits=ALL^end.live;bits;bits&=bits-1) {
                        int i=first(bits);
                        bool high=!((k.positive^end.on)>>i&1);
                        region.add(high,-b[i]/w.a[i],-m[i]/w.a[i]);
                    }
                    region.edges(row,lo,hi,out,stat[1]);
                }
            }
        }
    }
    return out-edges;
}
