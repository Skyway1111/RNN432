// The second candidate pair randomizes the dependence of the first two gradients.
#include "kernel.cpp"

extern "C" void challenge(int steps,int i,int j,double *states,const double *x,
                           const double *sign,const double *u,const double *rates) {
    for(int t=0;t<steps;t++,x+=15*B) {
        double eta=rates[3*t],im=rates[3*t+1],iv=rates[3*t+2];
        for(int a=0;a<4;a++) {
            double *w=states+a*96,*m=w+32,*v=m+32,g[32],p[32],q[32];
            double r[2],z[2];
            gradient(w,x,g);
            for(int k=1;k>=0;k--) {
                gradient(w,x+(1+2*k)*3*B,p);
                gradient(w,x+(2+2*k)*3*B,q);
                r[k]=std::abs((p[i]-q[i])*(p[j]-q[j]));
                z[k]=(p[i]+q[i])*(p[j]+q[j]);
            }
            double f=std::max(r[0],r[1])==0 ? 0 :
                ((z[0]>z[1])-(z[0]<z[1]))*r[1]/std::max(r[0],r[1]);
            bool positive=(a<2 ? -1 : 1)*sign[t]>0;
            bool same=u[t]<.5*(1+(a%2 ? -f : f));
            g[i]=positive ? std::max(p[i],q[i]) : std::min(p[i],q[i]);
            g[j]=(positive==same) ? std::max(p[j],q[j]) : std::min(p[j],q[j]);
            for(int k=0;k<32;k++) {
                m[k]=.9*m[k]+.1*g[k];
                v[k]=.999*v[k]+.001*g[k]*g[k];
                w[k]=(1-.001*eta)*w[k]-eta*im*m[k]/(std::sqrt(v[k]*iv)+1e-8);
            }
        }
    }
}
