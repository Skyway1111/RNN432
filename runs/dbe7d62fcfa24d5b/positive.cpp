// Post-primary check: nonnegative weights at the same conditional first two moments as H.
#include "noise.cpp"

extern "C" void thin(Train train,int start,int n,int k,const double *x,const int *cuts,
                     const double *orig,const double *pool,const double *coin,State *s,
                     double *trace,double *stats) {
    const int release[2]={};
    double out[10];
    int K=2+3*k;
    for(int l=0;l<n;l++,x+=2*B) {
        int t=start+l;
        double mse=0., hit=0., target=0.;
        Pair selected{orig+cuts[l],orig+n*B+cuts[l],cuts[l+1]-cuts[l]};
        for(int b=cuts[l];b<cuts[l+1];b++) {
            double sum=0., sum2=0., first=0.;
            for(int a=0;a<rep;a++) {
                const double *u=pool+b*rep+a;
                double g=contribution(s->w,K,{u,u+cuts[n]*rep,1}).total;
                if(!a) first=g;
                sum+=g;
                sum2+=g*g;
            }
            double mean=sum/rep, m2=sum2/rep;
            double factor=m2>0. ? std::clamp(1.+3.2*(1.-mean*mean/m2),1.,4.2) : 1.;
            if(factor*coin[b]<1.) { target+=factor*first; hit++; }
            mse=std::max(mse,std::abs((factor*m2-mean*mean)-4.2*(m2-mean*mean))/(1.+m2));
        }
        double change=.1*(target-contribution(s->w,K,selected).total)/B;
        train(t,1,1,x,s->w,out,release);
        Clock c{.04/std::sqrt(2.)*(t/16384.)*std::pow(.01,2.*t/1048576.),
                1./std::sqrt(1.-std::pow(.999,t+1))};
        s->m[K]+=change;
        s->w[K]+=c.step(change,s->v[K]);
        if((l+1)%128==0) {
            std::memcpy(trace,s->w,10*sizeof(double));
            trace+=10;
        }
        stats[0]+=hit;
        stats[1]+=selected.n;
        stats[2]=std::max(stats[2],mse);
    }
}
