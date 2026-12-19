// Y_{ijt} for a runner-up among ten independent quantiles. Return the two groups
// containing slot 9 or 10 but not both, and optionally their 120-triple total.
#include <algorithm>

namespace {
struct Site {
    double u, g, b, c;
    explicit Site(double x) : u(x) {
        const double x3=x*x*x, x6=x3*x3, x8=x6*x*x;
        g=x6*(7-9*x);
        b=x8*(.875-x);
        c=x6*x*(1-1.125*x);
    }
    double integral(const Site& v) const {
        return 1./360+b+v.b-(u>v.u? c:v.c);
    }
    double factor(const Site& v) const {return u-(v.u<=u);}
};

void add(double* out,int i,int j,int k,double a,double b,double c) {
    const double offset=(a+b+c)/7;
    out[i]+=a+offset;
    out[j]+=b+offset;
    out[k]+=c+offset;
}
}

extern "C" void groups(int n,const double* u,double* out,int full) {
    for (int row=0;row<n;row++,u+=10,out+=(2+full)*10) {
        Site s[10]={Site(u[0]),Site(u[1]),Site(u[2]),Site(u[3]),Site(u[4]),
                    Site(u[5]),Site(u[6]),Site(u[7]),Site(u[8]),Site(u[9])};
        double q[10][10]{}, h[10][10]{};
        for (int i=0;i<10;i++) for (int j=i+1;j<10;j++) {
            q[i][j]=s[i].factor(s[j]);
            q[j][i]=s[j].factor(s[i]);
            h[i][j]=h[j][i]=s[i].integral(s[j]);
        }
        for (int i=0;i<8;i++) for (int j=i+1;j<(full?9:8);j++) {
            for (int k=full?j+1:8;k<10;k++) {
                double a=s[i].g*q[i][j]*q[i][k]-h[j][k];
                double b=s[j].g*q[j][i]*q[j][k]-h[i][k];
                double c=s[k].g*q[k][i]*q[k][j]-h[i][j];
                if (k>=8 && j<8) add(out+(k-8)*10,i,j,k,a,b,c);
                if (full) add(out+20,i,j,k,a,b,c);
            }
        }
        for (int k=0;k<2+full;k++) {
            double* v=out+10*k;
            double m=0;
            for (int i=0;i<10;i++) m+=v[i];
            for (int i=0;i<10;i++) v[i]-=.1*m;
        }
    }
}
