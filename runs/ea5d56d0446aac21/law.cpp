// Jointly integrate the empirical winner distribution under independent batches.
#include "intervals.cpp"
#include <vector>
struct Point {
    double t;
    int model,y;
    bool operator<(const Point& z) const {return t<z.t;}
};
constexpr int SINGLE=5, K=32, BINS=6, OUT=11;
extern "C" void law(int d,int n,int size,const double* labels,const double* w,const double* drives,double* out) {
    std::vector<Point> steps;
    for(int j=0;j<size;j++) {
        steps.clear();
        const auto l=labels+5*j;
        Row row{int(l[0]),int(l[1]),n-1,l[2],l[3],l[4]};
        int who[SINGLE+K];
        int counts[BINS][N]={},squares[BINS]={};
        auto change=[&](int k,int y,int shift) {
            if(k<SINGLE) return;
            for(int i=0;i<BINS;i++) if(k-SINGLE<(1<<i)) {
                int& c=counts[i][y];
                squares[i]+=2*c*shift+1;
                c+=shift;
            }
        };
        for(int k=0;k<SINGLE+K;k++) {
            const double* values=w+k*d*(n+1);
            Curve curve{values,values+d,drives+(k*size+j)*d,d,n};
            Env e;
            sweep(e,curve,curve,0);
            who[k]=e.id[0];
            change(k,who[k],1);
            for(int r=1;r<e.n;r++) steps.push_back({e.edge[r-1],k,e.id[r]});
        }
        steps.push_back({row.s,-1,0}); steps.push_back({row.m,-1,0}); steps.push_back({LIM,-1,0});
        std::sort(steps.begin(),steps.end());
        double left=ZERO;
        for(auto ev:steps) {
            if(ev.t>left) {
                double wt=mass(left,ev.t);
                int band=(left>=row.s)+(left>=row.m), label=row.label(band);
                int before=who[0],truth=who[1];
                for(int i=0;i<SINGLE+BINS;i++) {
                    int b=i-SINGLE;
                    int winner;
                    double sq,pold,py,ptrue,Q;
                    if(b<0) {
                        winner=who[i];
                        pold=winner==before;
                        py=winner==truth;
                        ptrue=winner==label;
                        Q=row.q(winner); sq=1.;
                    } else {
                        int count=1<<b;
                        auto freq=[&](int s){return double(counts[b][s])/count;};
                        pold=freq(before); py=freq(truth); ptrue=freq(label);
                        Q=freq(row.a)-freq(row.b);
                        sq=double(squares[b])/(count*count);
                        // Prefer no change on a vote tie.
                        winner=before;
                        for(int a=0;a<n;a++) if(counts[b][a]>counts[b][winner]) winner=a;
                    }
                    auto y=out+(i*size+j)*OUT;
                    y[0]+=wt*(.5*(1+sq)-py);
                    y[1]+=wt*(1-pold);
                    y[2]+=wt*(1-py);
                    y[3]+=wt*.5*(1-sq);
                    y[4]+=wt*(winner!=before);
                    y[5]+=wt*(winner!=before && winner==truth);
                    y[6]+=wt*(winner!=truth);
                    y[7]+=wt*row.factor(band)*(Q-row.q(before));
                    y[8]+=wt*(ptrue-(label==before));
                    y[9]+=wt*(label==before ? 1-ptrue : ptrue);
                    y[10]+=wt*(pold-(before==truth))*(pold-(before==truth));
                }
                left=ev.t;
            }
            if(ev.model>=0) {
                assert(ev.model<SINGLE+K);
                change(ev.model,who[ev.model],-1);
                who[ev.model]=ev.y;
                change(ev.model,ev.y,1);
            }
        }
    }
}
