#include "resolve.cpp"

extern "C" void horizon(int n, const int *start, const int *who, const double *rates,
                        const double *table, double *state, int *events, double *early) {
    for (int i=0;i<n;++i,state+=30,events+=4) {
        int j=who[i];
        double *m=state+10, *v=m+10, first=state[j];
        bool crossed=false;
#ifdef REFINE
        orientation=first>0 ? 1 : -1;
#endif
        for(int t=start[i];t<16384;++t) {
            double g[10], h[10];
            field(state,table,g,h);
            const double *lr=rates+3*t;
            for(int k=0;k<10;++k) {
                double second=g[k]*g[k];
                second+=(h[k]-second)/1024.;
                m[k]=.9*m[k]+.1*g[k];
                v[k]=.999*v[k]+.001*second;
                state[k]=lr[0]*state[k]-lr[1]*m[k]/(lr[2]*std::sqrt(v[k])+1e-8);
            }
            int dt=t-start[i]+1;
            if (dt==4096) {
                *early++=state[0];
                *early++=state[1];
            }
            bool other=state[j]*first<0;
            if (crossed!=other) {
                if (events[3]<2) events[events[3]]=dt;
                events[2]=dt;
                events[3]++;
                crossed=other;
            }
        }
    }
}
