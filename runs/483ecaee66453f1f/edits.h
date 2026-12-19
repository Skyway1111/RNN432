// For the aligned state, a change to the coefficient in g_A leaves the logit alone.
static inline double delayed(const State& s,Grad f,double past) {
    return s.w[A]>0&&s.w[B]>0 ? (past-s.w[C])*f.g[K]/s.w[B] : 0.;
}

// 0 native, 1/2/3 remove cross-path always/negative/positive, 4 lag, 5 reflect.
// 6..9 replay an external forcing on A,L,K,C. delta records the signed dose.
extern "C" void variant(int t,int n,int mode,const double *xy,State* s,State* out,
                        const double* force,double* delta) {
    for(int i=0;i<n;i++,xy+=2*M) {
        auto f=grad(s->w,xy);
        double d=0.;
        if(mode==1||(mode==2&&s->w[A]<0)||(mode==3&&s->w[A]>0))d=-f.cross;
        if((mode==4||mode==5)&&i>=8)d=delayed(*s,f,out[i-8].w[C])*(mode==4?1.:-1.);
        if(mode>=6)d=force[i];
        int index=mode==7 ? L : mode==8 ? K : mode==9 ? C : A;
        f.g[index]+=d;
        delta[i]=d;
        update(*s,Clock(t+i),f);
        out[i+1]=*s;
    }
}

static inline void adaptive(State& s, Clock h, Grad f, double numerator, double square) {
    auto old=s;
    update(s,h,f);
    s.m[A]=.9*old.m[A]+.1*numerator;
    s.v[A]=.999*old.v[A]+.001*square*square;
    s.w[A]=h.decay*old.w[A]-h.rate*s.m[A]/(h.scale*std::sqrt(s.v[A])+1e-8);
}

// Inputs and output at t already include the kick. Tapes use the same post-kick clock.
// Record the local path removed, the extra coefficient edit and actual A-gradient edit.
extern "C" void pulse(int t,int n,int duration,int mode,const double* xy, State* out,
                      const double* tape,double* doses) {
    State s=out[0];
    for(int i=0;i<n;i++,xy+=2*M) {
        auto f=grad(s.w,xy);
        Clock h(t+i);
        double whole=f.g[A], cross=f.cross;
        if(i<duration) {
            double diff=0.;
            f.g[A]=cross;
            if((mode==4||mode==10||mode==11)&&i<16) {
                double c=tape[i];
                if(mode==10)c=std::copysign(std::abs(s.w[C]),c);
                if(mode==11)c=std::copysign(std::abs(c),s.w[C]);
                diff=s.w[A]?(c-s.w[C])*f.g[C]/s.w[A]:0.;
                f.g[A]+=diff;
            }
            if(mode==5||mode==6)f.g[mode==5?L:K]+=tape[i];
            if(mode==12)f.g[A]=whole+tape[i];
            if(mode==7)f.g[C]=0.;
            if(mode==8&&s.w[A])f.g[A]+=(out[0].w[C]-s.w[C])*f.g[C]/s.w[A];
            if(mode==9)f.g[A]=0.;
            doses[3*i]=whole-cross;
            doses[3*i+1]=diff;
            doses[3*i+2]=f.g[A]-whole;
            if(mode==2||mode==3)adaptive(s,h,f,mode==2?cross:whole,mode==3?cross:whole);
            else update(s,h,f);
        } else update(s,h,f);
        out[i+1]=s;
    }
}

// Pair the corrections before Adam. For ±1,±2 put excess budget on B or K.
extern "C" void matched(int t,int u,int n,int duration,int mode,const double* xy, State* one,
                        State* two,double* doses) {
    for(int i=0;i<n;i++,xy+=2*M) {
        auto f=grad(one[i].w,xy),g=grad(two[i].w,xy);
        if(i<duration) {
            double x=f.g[A]-f.cross,y=g.g[A]-g.cross;
            double d=std::min(std::abs(x),std::abs(y));
            if(mode==0) {
                f.g[A]=std::abs(x)<=d?f.cross:f.g[A]-std::copysign(d,x);
                g.g[A]=std::abs(y)<=d?g.cross:g.g[A]-std::copysign(d,y);
            } else {
                int index=std::abs(mode)==1?B:K;
                d=std::max(std::abs(x),std::abs(y));
                double extra=std::sqrt(std::abs(x*x-y*y))*(mode>0?1.:-1.);
                if(std::abs(x)<std::abs(y))f.g[index]+=extra;
                else g.g[index]+=extra;
                f.g[A]=f.cross;
                g.g[A]=g.cross;
            }
            doses[i]=d;
        }
        one[i+1]=one[i];
        two[i+1]=two[i];
        update(one[i+1],Clock(t+i),f);
        update(two[i+1],Clock(u+i),g);
    }
}
