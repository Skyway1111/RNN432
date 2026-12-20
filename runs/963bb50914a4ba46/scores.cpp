// Same logits as training. Class residual is minus d CE/d z_target.
#include "../../az/learner.cpp"

extern "C" void score(const W *w, int batches, const float *x, float *q, int *hit) {
    Batch b;
    int count=0;
    for(int t=0;t<batches;t++,x+=10240,q+=1024) {
        for(int j=0;j<1024;j+=128) {
            b.inputs(x+j,1024);
            b.forward(*w);
            for(int k=0;k<B;k++) {
                V residual=scalar(0), maxp=scalar(-1), arg=scalar(-1);
                for(int i=0;i<N;i++) {
                    V y=where(b.label[k]==scalar(i),scalar(1),scalar(0));
                    residual-=b.p[i][k]*y;
                    V p=b.p[i][k]+y;
                    arg=where(p>maxp,scalar(i),arg);
                    maxp=bigger(p,maxp);
                }
                _mm512_storeu_ps(q+j+16*k,residual);
                count+=__builtin_popcount(_mm512_cmp_ps_mask(arg,b.label[k],_CMP_EQ_OQ));
            }
        }
    }
    *hit=count;
}

// Use raw logits on the scoring panels, even at float32 ties.
extern "C" int classify(const W *w, int batches, const float *x, int *choices) {
    Batch b;
    int count=0;
    for(int t=0;t<batches;t++,x+=10240) {
        for(int j=0;j<1024;j+=128) {
            b.inputs(x+j,1024);
            b.forward(*w);
            for(int k=0;k<B;k++) {
                V best=scalar(-INFINITY), arg=scalar(-1);
                for(int i=0;i<N;i++) {
                    V z=scalar(0);
                    for(int l=0;l<D;l++) z=_mm512_fmadd_ps(scalar(w->o[i][l]),b.h[l][9][k],z);
                    arg=where(z>best,scalar(i),arg);
                    best=bigger(z,best);
                }
                if(choices) _mm512_storeu_si512(choices+t*1024+j+16*k,_mm512_cvtps_epi32(arg));
                count+=__builtin_popcount(_mm512_cmp_ps_mask(arg,b.label[k],_CMP_EQ_OQ));
            }
        }
    }
    return count;
}

extern "C" int hits(const W *w, int batches, const float *x) {
    return classify(w,batches,x,nullptr);
}
