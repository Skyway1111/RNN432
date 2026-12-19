#include "../../az/tiny.cpp"
#include "polar.h"

struct State { double w[10],m[10],v[10]; };
struct Rate { double lr,b1,b2; };
// 9 = ordinary. The exponents apply to Adam mobility, not the raw v update.
struct Arm { int input, readout, recurrent, match, tail; };
struct Info { double distance, dose, balance, bad, miss, steps, lost; };

static void geometric(double& a, double& b, int k, double x, double y) {
    if (k==9) return;
    double g=std::sqrt(a*b), r=k==0 ? 1. : std::sqrt(k>0 ? x/y : y/x);
    a=g*r; b=g/r;
}
static void mobility(double *D,const double *w,const Arm& arm) {
    double a=std::abs(w[0]),b=std::abs(w[1]),p=std::abs(w[8]-w[6]),q=std::abs(w[9]-w[7]);
    geometric(D[0],D[1],arm.input,a,b);
    geometric(D[6],D[7],arm.readout,p,q);
    geometric(D[8],D[9],arm.readout,p,q);
    int k=arm.recurrent;
    if (k==9) return;
    if (k==2 || k==3) {
        // Within-column (k=2) or within-row (k=3) normalization, otherwise unedited.
        for(int i=0;i<2;i++)
            if(k==2) geometric(D[2+i],D[4+i],0,1,1);
            else geometric(D[2+2*i],D[3+2*i],0,1,1);
    } else {
        double g=std::sqrt(std::sqrt(D[2]*D[3]*D[4]*D[5]));
        double x=std::sqrt(a/b),y=std::sqrt(p/q);
        if(k==0) x=y=1.;
        if(k<0) {x=1./x;y=1./y;}
        D[2]=g*x*y;D[3]=g*y/x;D[4]=g*x/y;D[5]=g/(x*y);
    }
}
static bool oriented(const double *w) {
    return w[0]*w[1]<0 && w[0]*(w[8]-w[6])<0 && w[1]*(w[9]-w[7])<0;
}

// dL/dz with S, c and both lambdas fixed, z = log(A/B).
static void split(const double* w, const double* g, double* edit, int mode) {
    int i=w[0]>0 ? 0 : 1, j=1-i;
    double p=w[6+i]-w[8+i], q=w[8+j]-w[6+j];
    double A=p*w[i], B=-q*w[j], f=A/(A+B);
    double dz=-(1.-f)*p*g[8+i]-f*q*g[8+j];
    for(int k=0;k<2;k++) {
        int a=2+2*i+k,b=2+2*j+k;
        double l=(1.-f)*p*w[a]+f*q*w[b];
        dz+=l*(f*g[b]/q-(1.-f)*g[a]/p);
    }
    double d=mode==2 ? dz : -dz;
    edit[i]=d/w[i]; edit[j]=-d/w[j];
    if(mode==3) d=-d;
    edit[6+i]=d/p; edit[6+j]=d/q;
    edit[8+i]=-d/p; edit[8+j]=-d/q;
}
extern "C" void check_split(int n, const double* w, const double* g, double* edit) {
    for(int i=0;i<n;i++) split(w+10*i,g+10*i,edit+10*i,1);
}

extern "C" void run(int n,int arms,const Rate *rate,const double *x,State *states,const Arm *cfg,Info *info) {
    for(int t=0;t<n;t++,x+=2048) for(int j=0;j<arms;j++) {
        auto &s=states[j];
        double g[10],D[10],ref[10],delta[10],add[10]={};
        const auto &a=cfg[j];
        auto &u=info[j];
        gradient(s.w,x,g,true,true);
        if(a.tail) {
            if(oriented(s.w)) split(s.w,g,add,a.tail);
            else ++u.bad;
        }
        for(int i=0;i<10;i++) {
            s.m[i]=.9*s.m[i]+.1*(g[i]+add[i]);
            s.v[i]=.999*s.v[i]+.001*g[i]*g[i];
            D[i]=1./(rate[t].b2*std::sqrt(s.v[i])+1.e-8);
            ref[i]=.001*s.w[i]+rate[t].b1*s.m[i]*D[i];
        }
        bool edit=a.input!=9 || a.readout!=9 || a.recurrent!=9;
        if(edit && oriented(s.w)) mobility(D,s.w,a);
        else if(edit) ++u.bad;
        double orig=0., changed=0.;
        for(int i=0;i<10;i++) {
            delta[i]=.001*s.w[i]+rate[t].b1*s.m[i]*D[i];
            orig+=ref[i]*ref[i];
            changed+=delta[i]*delta[i];
        }
        // match=1 rescales the untreated direction to the counterfactual length at this state.
        // match=2 rescales the edited direction to the untreated length at this state.
        double factor=1.;
        if(a.match && orig*changed>0.) {
            factor=std::sqrt(a.match==1 ? changed/orig : orig/changed);
            if(a.match==1) std::copy_n(ref,10,delta);
        }
        double len=0.,dose=0.;
        for(int i=0;i<10;i++) {
            double d=factor*delta[i];
            s.w[i]-=rate[t].lr*d;
            dose+=(d-ref[i])*(d-ref[i]);len+=d*d;
        }
        u.distance+=rate[t].lr*std::sqrt(len);
        u.dose+=rate[t].lr*std::sqrt(dose);
        u.balance+=rate[t].lr*std::sqrt(orig);
        double aim=a.match==2 ? orig : changed;
        u.miss=std::max(u.miss,std::abs(len-aim)/(1.e-24+aim));
        u.steps++;
        if(!oriented(s.w)) ++u.lost;
    }
}

extern "C" void early(int n,int arms,const Rate *rate,const double *rule,State *states) {
    for(int j=0;j<arms;j++) {
        auto &s=states[j];
        for(int t=0;t<n;t++) {
            double g[10]={},q[10]={};
            field(s.w,rule,g,q);
            for(int i=0;i<10;i++) {
                s.m[i]=.9*s.m[i]+.1*g[i];
                double moment=g[i]*g[i]+std::max(0.,q[i]-g[i]*g[i])/1024;
                s.v[i]=.999*s.v[i]+.001*moment;
                s.w[i]-=rate[t].lr*(.001*s.w[i]+rate[t].b1*s.m[i]/(rate[t].b2*std::sqrt(s.v[i])+1.e-8));
            }
        }
    }
}
