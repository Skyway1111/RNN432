#include "resolve.cpp"

// One independent draw per unique gradient coordinate; the two output rows stay opposite.
extern "C" void noisy(int n, int cut, int j, const int *masks, const double *rates,
                      const double *table, const double *noise, double *states, int *last) {
    for (int i=0;i<n;++i,states+=30) {
        double *m=states+10, *v=m+10, first=states[j];
        bool previous=false;
        for(int t=cut;t<16384;++t) {
            double g[10], h[10];
            field(states,table,g,h);
            const double *lr=rates+3*t, *draw=noise+8*(t-cut);
            for(int k=0;k<10;++k) {
                int a=k<8 ? k : k-2;
                double second=g[k]*g[k], variance=std::max(0., (h[k]-second)/1024.);
                if(masks[i] & (1<<a)) {
                    g[k]+=(k<8 ? draw[a] : -draw[a])*std::sqrt(variance);
                    second=g[k]*g[k];
                } else second+=variance;
                m[k]=.9*m[k]+.1*g[k];
                v[k]=.999*v[k]+.001*second;
                states[k]=lr[0]*states[k]-lr[1]*m[k]/(lr[2]*std::sqrt(v[k])+1e-8);
            }
            bool crossed=states[j]*first<0;
            if (previous!=crossed) last[i]=t+1-cut;
            previous=crossed;
        }
    }
}
