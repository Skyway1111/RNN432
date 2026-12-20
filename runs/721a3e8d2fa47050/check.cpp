// Independent winner intervals by intersection. Only the three possible labels can score.
#include <algorithm>
#include <cmath>
using std::max;
using std::min;

static double phi(double x) { return std::erfc(-x/std::sqrt(2.0))*.5; }

extern "C" void check(int n,const double *a,const double *o,const double *x,
                      const double *drive,double *total) {
    for (int row=0;row<n;++row,x+=9,drive+=16) {
        int m=0,s=1;
        if(x[s]>x[m]) std::swap(s,m);
        for(int j=2;j<9;++j) {
            if(x[j]>x[m]) {s=m;m=j;}
            else if(x[j]>x[s]) s=j;
        }
        double offset=phi(x[m])+phi(x[s])-1;
        double knots[18]={-12};
        int N=1;
        for(int j=0;j<16;++j) if(a[j]!=0) {
            double v=-drive[j]/a[j];
            if(v>-12 && v<12) {
                int i=N++;
                while(i>1 && v<knots[i-1]) {knots[i]=knots[i-1];--i;}
                knots[i]=v;
            }
        }
        knots[N]=12;
        double y[3]={};
        for(int k=0;k<N;++k) {
            double L=knots[k],H=knots[k+1];
            if(!(L<H)) continue;
            double u[10]={},v[10]={};
            for(int j=0;j<16;++j) if(drive[j]+a[j]*((L+H)*.5)>0) {
                for(int l=0;l<10;++l) {
                    u[l]+=drive[j]*o[16*l+j];
                    v[l]+=a[j]*o[16*l+j];
                }
            }
            for(int id:{m,s,9,-1}) {
                const int candidate=id<0?m:id;
                double l=L,h=H;
                const int start=id<0?s:0,end=id<0?s+1:10;
                for(int j=start;j<end && l<h;++j) {
                    double b=u[candidate]-u[j],a1=v[candidate]-v[j];
                    if(a1>0) l=max(l,-b/a1);
                    else if(a1<0) h=min(h,-b/a1);
                    else if(b<0 || (b==0 && j<candidate)) l=h;
                }
                if(!(l<h)) continue;
                const double pl=phi(l),ph=phi(h),mass=ph-pl;
                const double low=x[s]<=l?0:x[s]>=h?mass:phi(x[s])-pl;
                const double high=x[m]>=h?0:x[m]<=l?mass:ph-phi(x[m]);
                const double f=high-low+offset*mass;
                if(id<0) y[2]+=f;
                else {
                    y[0]+=.5*((id==m)-(id==s))*f;
                    y[1]+=id==m?high:id==s?low:mass-low-high;
                }
            }
        }
        for(int j=0;j<3;++j) total[j]+=y[j];
    }
}
