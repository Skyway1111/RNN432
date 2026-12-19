#include "step.cpp"

// c_j = |w_j| sum_i R_ij d_i / S, S = -w dot d. Native unit order.
static void centers(const double *w, double *c, double N[2][10]) {
    double d[] = {w[8]-w[6],w[9]-w[7]}, S = -(d[0]*w[0]+d[1]*w[1]);
    for (int j=0;j<2;++j) {
        double u=std::abs(w[j]);
        c[j]=u*(w[2+j]*d[0]+w[4+j]*d[1])/S;
        for (int i=0;i<2;++i) {
            N[j][i]=c[j]*d[i]/S+(i==j ? c[j]/w[i] : 0.);
            N[j][2+2*i+j]=u*d[i]/S;
            N[j][8+i]=(u*w[2+2*i+j]+c[j]*w[i])/S;
            N[j][6+i]=-N[j][8+i];
        }
    }
}

static void correction(const double *w,const double *g,const double *D,double *add,int mode) {
    double N[2][10]={},B[2][10]={}, c[2],target[2],back[10],gc[2],a=0,b=0,e=0;
    centers(w,c,N);
    for(int j=0;j<2;++j) {
        c[j]-=std::copysign(1.,w[j]);
        gc[j]=-(w[0]*g[2+j]+w[1]*g[4+j])/std::abs(w[j]);
    }
    for(int i=0;i<10;++i) {
        a+=N[0][i]*D[i]*N[0][i];
        b+=N[0][i]*D[i]*N[1][i];
        e+=N[1][i]*D[i]*N[1][i];
    }
    double det=a*e-b*b, x=(e*c[0]-b*c[1])/det, y=(a*c[1]-b*c[0])/det;
    for(int i=0;i<10;++i) back[i]=w[i]-D[i]*(N[0][i]*x+N[1][i]*y);
    centers(back,target,B);
    for(int i=0;i<10;++i) {
        double val=gc[0]*(B[0][i]-N[0][i])+gc[1]*(B[1][i]-N[1][i]);
        add[i]=(mode==2 || (mode==3 && i>=2 && i<6) || (mode==4 && (i<2 || i>=6))) ? -val : val;
    }
}

extern "C" void transport(int n,int arms,const Rate *rate,const double *data,State *s,
                          const int *mode,double *info) {
    for(int j=0;j<n;++j,data+=2048) for(int k=0;k<arms;++k) {
        auto &u=s[k];
        double g[10],D[10],add[10]={};
        gradient(u.w,data,g,true,true);
        for(int i=0;i<10;++i) {
            u.v[i]=.999*u.v[i]+.001*g[i]*g[i];
            D[i]=1./(rate[j].b2*std::sqrt(u.v[i])+1.e-8);
        }
        if(oriented(u.w)) {
            if(mode[k]>=5) mobility(D,u.w,Arm{9,9,0,0,0});
            if(mode[k]%5) correction(u.w,g,D,add,mode[k]%5);
        } else info[2*k]+=1.;
        for(int i=0;i<10;++i) {
            info[2*k+1]+=add[i]*add[i];
            u.m[i]=.9*u.m[i]+.1*(g[i]+add[i]);
            u.w[i]-=rate[j].lr*(.001*u.w[i]+rate[j].b1*u.m[i]*D[i]);
        }
    }
}
