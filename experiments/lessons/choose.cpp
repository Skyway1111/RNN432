// Scores use the current model before the candidate batch is learned.
#include "../../az/learner.cpp"
#include <cstdint>

namespace {
extern "C" V _ZGVeN16v_logf(V);
constexpr int rows = 1024;
enum { Easy=1, Margin, Correct, Confident, Gap, Upper };

static V gap(const Batch &b,int k,int rule) {
    V hi=scalar(-INFINITY), next=hi, third=hi, energy=scalar(0);
    for(int t=0;t<N;t++) {
        V v=b.x[t][k];
        energy=_mm512_fmadd_ps(v,v,energy);
        third=bigger(third,smaller(v,next));
        next=bigger(next,smaller(v,hi));
        hi=bigger(hi,v);
    }
    V diff=rule==Upper?hi-next:smaller(hi-next,next-third);
    return diff/_mm512_sqrt_ps(bigger(energy,scalar(1.e-30f)));
}

static V quality(const Batch &b,int k,int rule) {
    V answer=scalar(0), other=scalar(-INFINITY), best=other, index=scalar(0);
    for(int i=0;i<N;i++) {
        V p=b.p[i][k], id=scalar(i);
        answer=where(b.label[k]==id,p,answer);
        other=where(b.label[k]==id,other,bigger(other,p));
        index=where(p>best,id,index);
        best=bigger(best,p);
    }
    if(rule==Correct)return where(index==b.label[k],scalar(1),scalar(0));
    if(rule==Margin)return answer-other;
    if(rule==Confident) {
        answer=best;
        other=scalar(-INFINITY);
        for(int i=0;i<N;i++)
            other=where(index==scalar(i),other,bigger(other,b.p[i][k]));
    } else index=b.label[k];
    // Log odds order probabilities even after the true probability rounds to 1.
    V sum=scalar(0);
    for(int i=0;i<N;i++) {
        V diff=where(index==scalar(i),scalar(-INFINITY),b.p[i][k]-other);
        sum+=_ZGVeN16v_expf(diff);
    }
    return answer-other-_ZGVeN16v_logf(sum);
}

static void score(const W &w,const float *x,int rule,float *out) {
    Batch b;
    for(int j=0;j<rows;j+=16*B) {
        b.inputs(x+j,rows);
        if(rule<Gap)b.logits(w);
        for(int k=0;k<B;k++) {
            V v=rule>=Gap?gap(b,k,rule):quality(b,k,rule);
            _mm512_storeu_ps(out+j+16*k,v);
        }
    }
}
}

extern "C" void rnn432_lesson(Learner *s,int step,int count,int rule,int pairs,
                              const float *x,uint8_t *mask) {
    float a[rows],b[rows],batch[N*rows];
    for(int j=0;j<count;j++,x+=2*N*rows,mask+=rows) {
        score(s->w,x,std::abs(rule),a);
        score(s->w,x+N*rows,std::abs(rule),b);
        for(int i=0;i<rows;i++)mask[i]=i<pairs && (rule>0?b[i]>a[i]:b[i]<a[i]);
        for(int t=0;t<N;t++)for(int i=0;i<rows;i++)
            batch[t*rows+i]=x[(mask[i]*N+t)*rows+i];
        rnn432_advance(s,step+j,1,rows,batch);
    }
}
