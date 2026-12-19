#include "recurrent.cpp"

// Project onto the last-vs-old axis or restore its orthogonal complement.
extern "C" void old_identity(Learner *s,int t,int count,const float *x,int mode,int j,float *record) {
    Batch batch;
    unsigned short mask[64];
    for(int k=0;k<count;++k) {
        W g={};
        Removal b={};
        float delta[D]={}, old[D];
        gradient(batch,s->w,1024,x+k*10240,0,j,g,b,delta,true,mask,0);
        auto raw=(mode&1)?b.d:b.u, binary=(mode&1)?b.vd:b.vu;
        for(int i=0;i<D;++i) old[i]=raw[i]-binary[i];
        float nr=norm(raw), no=norm(old);
        for(int i=0;i<D;++i) {
            delta[i]=(mode<2)?binary[i]:raw[i]-(no>0?nr*(old[i]/no):0.f);
            g.r[j][i]+=delta[i];
            record[i]=delta[i];
            old[i]=raw[i]-delta[i];
        }
        record[16]=nr;
        record[17]=no;
        record[18]=norm(old);
        record+=19;
        adam(t+k,1,*s,g);
    }
}
