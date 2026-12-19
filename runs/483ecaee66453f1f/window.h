// The state is read before the next training batch. Forecast the other window without data.
struct Boundary {
    double cut, coast;
};
static Boundary boundary(const State& s, Clock h) {
    double da=h.scale*std::sqrt(s.v[A])+1e-8, dc=h.scale*std::sqrt(s.v[C])+1e-8;
    double force=std::log(2.)/(tau*s.w[B]*std::sqrt(da*dc));
    double trace=h.decay+.9+.1*h.lr*force;
    double lambda=.5*(trace+std::sqrt(trace*trace-3.6*h.decay));
    double score=s.w[A]-s.w[C]*std::sqrt(dc/da)
                -.9*h.lr/(lambda-.9)*(s.m[A]/da-s.m[C]/std::sqrt(da*dc));
    return {score,s.w[A]-9*h.lr*s.m[A]/da};
}

static void ahead(State& s, Clock h) {
    auto w=s.w;
    double r=-w[K]-w[C]*w[A]/w[B];
    double g=-w[E]*std::max(1/std::sqrt(2.)-r/std::sqrt(1+r*r),0.)/std::sqrt(8*pi)
            -std::log(2.)/(tau*w[B]*(1+r*r));
    double local=w[D]*pi*pi/(24*std::sqrt(tau)*std::pow(w[E]*w[B],2));
    Grad f={{w[C]*g+local,0.,w[A]*g,w[B]*g},w[C]*g};
    auto initial=s;
    update(s,h,f);
    for(int i:{B,L,J,D,E}) {
        s.w[i]=initial.w[i];
        s.m[i]=initial.m[i];
        s.v[i]=initial.v[i];
    }
}

extern "C" int choose(int t,int late,const State& s, double *info) {
    auto w=s.w;
    if(!(t>=8192&&t<=15848&&w[A]>0&&w[A]<.05&&w[B]>3&&w[D]<0&&w[E]*w[B]<-80
         &&w[J]*w[B]<-3*w[A]&&(late?w[C]<0:w[C]>0)))return 0;
    State z=s;
    auto b=boundary(s,Clock(t));
    double best=0.;
    for(int j=1;j<=24;j++) {
        ahead(z,Clock(t+j-1));
        if(z.w[A]<=0)break;
        auto q=boundary(z,Clock(t+j));
        auto r=late?z.w:s.w, o=late?s.w:z.w;
        auto br=late?q:b,bo=late?b:q;
        double base=std::max(std::max(r[A],o[A]),br.cut);
        double gap=bo.cut-base, dose=base+.36*gap;
        if(!(r[C]>.01*r[A]&&o[C]<0&&gap>.22*base&&gap>.00003&&dose<.05
             &&std::abs(r[A]-o[A])<.15*base&&br.cut<=r[A]+.02*base
             &&bo.coast<=br.coast+.1*base))continue;
        double merit=std::min(gap/base,1.);
        if(merit<=best)continue;
        best=merit;
        double u[]={double(t),double(late),double(j),dose,r[A],o[A],r[C],o[C],
                    br.cut,bo.cut,br.coast,bo.coast};
        std::memcpy(info,u,sizeof u);
    }
    return best>0;
}

extern "C" int search_window(int t,int n,int late,const double *xy,State* s, double *info) {
    for(int i=0;i<n;i++,xy+=2*M) {
        if(s->w[A]<=0)return -(t+i);
        if(choose(t+i,late,*s,info))return t+i;
        if(t+i>=15848)return -15849;
        update(*s,Clock(t+i),grad(s->w,xy));
    }
    return 0;
}
