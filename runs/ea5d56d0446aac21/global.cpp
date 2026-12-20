// Compactify the entire last-input line. x=t/(1-|t|); scaling logits by 1-|t| preserves ranks.
#include "intervals.cpp"
void global(Env& all, Curve w) {
    double a[D];
    for(int s:{-1,1}) {
        for(int j=0;j<w.d;j++) a[j]=w.a[j]-s*w.r[j];
        Env e;
        Curve c{a,w.o,w.r,w.d,w.n};
        sweep(e,c,c,0);
        for(int j=0;j<e.n;j++) {
            double t=clamp(e.edge[j],s<0?-1.:0.,s<0?0.:1.);
            if(t==-1.) continue;
            // Map t to an ordered finite interval for Env, keep exterior winners in the mask.
            all.put(t,e.id[j]);
        }
    }
}

extern "C" void auditline(int d,int n,int m,const double* values,const double* drives,double* out) {
    for(int i=0;i<m;i++) {
        Env e[4],old;
        for(int k=0;k<4;k++) {
            auto p=values+k*d*(n+1);
            Curve c{p,p+d,drives+(k*m+i)*d,d,n};
            sweep(e[k],c,c,0);
            if(!k) global(old,c);
        }
        int idx[4]={},j=0;
        double x=ZERO;
        for(;j<old.n;j++) if(old.edge[j]>ZERO/(1-ZERO)) break;
        while(x<LIM) {
            double t=old.edge[j];
            double end=t>=1. ? LIM : min(LIM,t/(1-std::abs(t)));
            if(end<=x){++j;continue;}
            int y[4];
            for(int k=0;k<4;k++) {
                y[k]=e[k].id[idx[k]];
                end=min(end,e[k].edge[idx[k]]);
            }
            double u=mass(x,end);
            auto r=out+12*i;
            if(y[0]!=old.id[j]) r[0]+=u;
            if(y[1]!=y[0]) {
                r[1]+=u;
                bool absent=!old.contains(y[1]);
                bool adjacent=(j>0 && old.id[j-1]==y[1])||(j+1<old.n && old.id[j+1]==y[1]);
                for(int k=0;k<3;k++) {
                    double hit=k==0||y[k+1]==y[1] ? u : 0;
                    if(absent) r[2+k]+=hit;
                    if(!adjacent) r[5+k]+=hit;
                    if(!e[0].contains(y[1])) r[8+k]+=hit;
                }
                if(absent && adjacent) r[11]+=u;
            }
            for(int k=0;k<4;k++) idx[k]+=(end==e[k].edge[idx[k]]);
            x=end;
        }
    }
}
