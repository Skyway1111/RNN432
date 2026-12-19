#include "loop.cpp"

extern "C" void gradients(int n,int k,const double *w,const double *xy,Grad *out) {
    for(int i=0;i<n;i++,w+=N)
        for(int h=0;h<k;h++) *out++=grad(w,xy+2*M*h);
}

// Closed weak-side law for U=|X|, V=-Y. Gaussian noise from two sector moments.
static void shock(const double *w, Grad& g, const double *z, bool shifted) {
    const double a=-w[A], d=w[D], l=w[L], r=std::sqrt(2.)-1, h=std::hypot(1.,l);
    const double scale=1/(4*std::sqrt(tau));
    double q=scale*(l<=-1 ? -1/(h-l) : l<0 ? h-std::sqrt(2.)+r*l : r*(l-1));
    double u=scale*(l<=-1 ? -1/(h*(h-l)) : l<0 ? l/h+r : r);
    double y=q-l*u;
    double t=std::atan(std::max(0.,-l)), b=std::sin(2*t)/4, c=(pi/2-t)/2, e=1/(4*pi);
    double v1=std::sqrt(std::max(0.,e*(c-b)-u*u));
    double v2=v1>0?(e*std::pow(std::cos(t),2)/2-u*y)/v1:0.;
    double v3=std::sqrt(std::max(0.,e*(c+b)-y*y-v2*v2));
    if(shifted) {double alt=std::copysign(std::abs(u),l); y+=l*(u-alt); u=alt;}
    u+=v1*z[0]/std::sqrt(M);
    y+=(v2*z[0]+v3*z[1])/std::sqrt(M);
    q=l*u+y;
    g.g[L]=a*d*u;
    g.g[D]=a*q;
    g.g[A]=g.cross-d*q;
}

extern "C" void sim(int t,int n,int mode,const Radial *tab,const double *noise,State *s,State *out) {
    for(int i=0;i<n;i++,noise+=26) {
        auto f=field(s->w,tab,noise);
        Clock h(t+i);
        auto g=f.draw;
        const double *w=s->w;
        if(mode==1) averaged(*s,h,f);
        else {
            if(w[A]<0&&w[D]<0&&w[L]<1) {
                if(mode==2)g.g[L]=0;
                if(mode==3)g.g[D]=0;
                if((mode==4||mode==7)&&w[B]>0&&-w[B]*w[E]>20&&w[J]<0&&
                   w[A]*w[D]<.10&&std::abs(w[A]*w[C])<.05*w[B])
                    shock(w,g,noise+24,mode==7);
                if(mode==5)g.g[A]=g.cross;
                if(mode==6)g.g[A]-=g.cross;
            }
            if(mode==10&&i<8)g.g[A]=g.cross;
            if(mode==11&&i>=1&&i<=8)g.g[A]=g.cross;
            if(mode==12&&i<8)g.g[A]-=g.cross;
            const bool in=w[A]<0&&w[D]<0&&w[L]<1;
            double old[2]={s->v[L],s->v[D]};
            update(*s,h,g);
            if(in&&mode==8&&w[A]>=0) s->m[L]=s->m[D]=0;
            if(in&&mode==9) {
                for(int k:{L,D}) {
                    double v=old[k==D], r=(k==D?2.:1.)*h.rate;
                    s->w[k]+=r*s->m[k]*(1/(h.scale*std::sqrt(s->v[k])+1e-8)
                                        -1/(h.scale*std::sqrt(v)+1e-8));
                }
            }
        }
        out[i]=*s;
    }
}

// Recompute only the readout derivative after hiding the C-dependent signal.
static double hide(const double *w,const double *xy) {
    double d=0;
    #pragma omp simd reduction(+:d)
    for(int i=0;i<M;i++) {
        double x=xy[i],y=xy[M+i],r=std::max(0.,w[A]*x),s=std::max(0.,w[B]*x);
        double u=std::max(0.,w[A]*y+w[J]*s+w[L]*r);
        double t=w[B]*y+w[K]*s;
        double z=w[D]*u+w[E]*std::max(0.,t+w[C]*r);
        double z0=w[D]*u+w[E]*std::max(0.,t);
        double e=std::exp(-std::abs(z)),e0=std::exp(-std::abs(z0));
        d+=u*((z0>0?1.:e0)/(1.+e0)-(z>0?1.:e)/(1.+e));
    }
    return d/M;
}

extern "C" void branch(int t,int length,int count,int,const int *arg,const double *xy,const int *modes,
                       State *paths,double *changes) {
    const int start=arg[0],n=arg[1],duration=arg[2];
    for(int i=start;i<start+length;i++,xy+=2*M) {
        Clock h(t+i-start);
        for(int j=0;j<count;j++) {
            auto s=paths[j*(n+1)+i];
            auto g=grad(s.w,xy);
            double d=0;
            int mode=modes[j];
            if(mode==1&&i<duration) {d=g.cross-g.g[A];g.g[A]=g.cross;}
            if(mode==2&&i>=1&&i<=duration) {d=g.cross-g.g[A];g.g[A]=g.cross;}
            if(mode==3&&i<duration) {d=-g.cross;g.g[A]-=g.cross;}
            // The immediately masked arm is arm 1. Tape replays are signed.
            if(mode==4&&i>=1&&i<=duration) {d=changes[n+i-1];g.g[A]+=d;}
            if(mode>=5&&mode<=8&&i<duration) {
                d=changes[n+i]*(mode==5?-1.:1.);
                g.g[mode==5?A:mode==6?L:mode==7?K:C]+=d;
            }
            if(mode==9&&i<duration) {d=hide(s.w,xy);g.g[D]+=d;}
            if(mode>=10&&mode<=13&&i<duration) {
                d=changes[n+i]*(mode==10?-1.:mode==11?1.:std::sqrt(2.));
                g.g[mode==10?D:mode==11?E:mode==12?L:C]+=d;
            }
            if(mode==14&&i<duration) {d=changes[j*n+i];g.g[D]+=d;}
            changes[j*n+i]=d;
            update(s,h,g);
            paths[j*(n+1)+i+1]=s;
        }
    }
}
