#include "../../az/tiny.cpp"

// Two directions each of all gradients, j, Q on j, non-Q on j, all but j, ±same size on k.
extern "C" void transfer(int step, int steps, int j, int p, const double *data,
                         double *delta, double *state, double *out) {
    for (int t=step;t<step+steps;++t,data+=2*batch,out+=14*weights) {
        double lr=.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.);
        double rate=lr/(1.-std::pow(.9,t+1)), scale=1./std::sqrt(1.-std::pow(.999,t+1));
        double masked[2*batch];
        for(int k=0;k<batch;++k) {
            bool q=p*data[k]<0 && p*data[batch+k]<0;
            masked[k]=q ? data[k] : 0.;
            masked[k+batch]=q ? data[k+batch] : 0.;
        }
        // In the all-gradient arm store translated weights, undoing the decayed offset at exit.
        train(t,1,2,data,state,out);
        for(int a=2;a<14;++a) {
            double *w=state+a*30, *m=w+10, *v=w+20;
            double other[10], g[10], alt[10];
            for(int i=0;i<10;++i) other[i]=w[i]+delta[10*(a%2)+i];
            gradient(w,data,g);
            gradient(other,data,alt);
            double diff=alt[j]-g[j];
            switch(a/2) {
                case 1: g[j]=alt[j]; break;
                case 2:
                case 3: {
                    double u[10], h[10];
                    gradient(w,masked,u);
                    gradient(other,masked,h);
                    double q=h[j]-u[j];
                    g[j]+= a/2==2 ? q : diff-q;
                    break;
                }
                case 4: for(int i=0;i<10;++i) if(i!=j) g[i]=alt[i]; break;
                case 5: g[1-j]+=diff; break;
                case 6: g[1-j]-=diff; break;
            }
            for(int i=0;i<10;++i) {
                m[i]=.9*m[i]+.1*g[i];
                v[i]=.999*v[i]+.001*g[i]*g[i];
                w[i]=(1.-.001*lr)*w[i]-rate*m[i]/(scale*std::sqrt(v[i])+1e-8);
                out[10*a+i]=w[i];
            }
        }
        for(int i=0;i<20;++i) {
            delta[i]*=1.-.001*lr;
            out[i]-=delta[i];
        }
    }
}
