// Auxiliary native check. Compile separately so the frozen main kernel stays unchanged.
#include "loop.cpp"
enum { Ordinary, NoNegative, ResetD, DoubleD, TakeWeight, Compensate, OtherRaw, OtherScaled,
       ResetC, FirstOnly, Arms };
struct Trail {
    double turns, first, firstD, win, openAge, charge, jump, sent, before, after;
};

static double tail(double dm,double v,int time) {
    double movement=0;
    for(int j=0;j<64;j++) {
        Clock h(time+j);
        dm*=.9;
        v*=.999;
        movement=h.decay*movement-2*h.rate*dm/(h.scale*std::sqrt(v)+1e-8);
    }
    return movement;
}

extern "C" void carry(int t,int n,int mode,int predicted,const double* rows,const Radial* table,
                      State* s,Trail* log,State* out) {
    double md=0,mc=0,w=0;
    int sentinel=t+n+1;
    *log={};
    log->win=log->openAge=log->first=log->firstD=sentinel;
    for(int i=0;i<n;i++,t++) {
        Clock h(t);
        bool active=s->w[A]<0;
        if(active) {
            md*=.9;
            mc*=.9;
            w*=h.decay;
        }
        Grad f=predicted ? field(s->w,table,rows+24*i).draw : grad(s->w,rows+2*M*i);
        if(active&&mode==NoNegative&&log->win==sentinel)f.g[A]-=f.cross;
        update(*s,h,f);
        if(!active&&s->w[A]<0) {
            if(log->first==sentinel)log->first=t+1;
            md=s->m[D];
            mc=s->m[C];
            w=s->w[D];
        }
        if(active&&s->w[A]>=0&&log->win==sentinel) {
            double dm=s->m[D]-md, kick=tail(dm,s->v[D],t+1);
            log->turns+=1;
            log->charge+=kick;
            log->jump+=s->w[D]-w;
            if(s->w[D]<0&&s->w[D]+kick>0&&log->openAge==sentinel) {
                log->openAge=t+1;
                log->before=s->w[D];
                log->after=s->w[D]+kick;
            }
            if(mode==ResetD||mode==Compensate||(mode==FirstOnly&&log->turns==1)) {
                s->m[D]=md;
                if(mode==Compensate)s->w[D]+=kick;
            }
            if(mode==OtherRaw)s->m[E]-=dm;
            if(mode==OtherScaled)
                s->m[E]-=dm*(h.scale*std::sqrt(s->v[E])+1e-8)/(h.scale*std::sqrt(s->v[D])+1e-8);
            if(mode==DoubleD)s->m[D]+=dm;
            if(mode==TakeWeight)s->w[D]=w;
            if(mode==ResetC)s->m[C]=mc;
            log->sent+=std::abs(dm);
        }
        if(s->w[D]>0&&log->firstD==sentinel)log->firstD=t+1;
        if(s->w[A]<0&&s->w[D]>0&&log->win==sentinel)log->win=t+1;
        if(out)out[i]=*s;
        if(predicted&&log->win!=sentinel)break;
    }
}
