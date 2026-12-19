// Same learner and batches as kernel.cpp, now only two sites share a separate pool.
#include "kernel.cpp"

extern "C" void isolate(int steps,int i,int j,double *states,const double *x,
                        const signed char *code,const double *rates) {
    for(int t=0;t<steps;t++,x+=9*B) {
        double eta=rates[3*t],im=rates[3*t+1],iv=rates[3*t+2];
        for(int a=0;a<8;a++) {
            double *w=states+a*96,*m=w+32,*v=m+32,g[32],p[32],q[32];
            gradient(w,x,g);
            gradient(w,x+3*B,p);
            gradient(w,x+6*B,q);
            auto *s=code+(a*steps+t)*2;
            for (int k:{i,j}) {
                switch(*s++) {
                    case 1: g[k]=p[k]; break;
                    case -1: g[k]=q[k]; break;
                    case 2: g[k]=std::max(p[k],q[k]); break;
                    case -2: g[k]=std::min(p[k],q[k]); break;
                }
            }
            for(int k=0;k<32;k++) {
                m[k]=.9*m[k]+.1*g[k];
                v[k]=.999*v[k]+.001*g[k]*g[k];
                w[k]=(1-.001*eta)*w[k]-eta*im*m[k]/(std::sqrt(v[k]*iv)+1e-8);
            }
        }
    }
}
