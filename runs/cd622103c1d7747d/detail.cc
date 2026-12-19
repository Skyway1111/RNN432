// Instrument the unchanged gap-time path with the pre- and post-win logits.
#include "flow.cc"

extern "C" void detail(const double *w,const Face *f,const Profile *prof,int n,float *z,int *work){
    Model model(w); Anchor a;
    int active=0;
    auto skip=[](V x,int lanes){ return 256-lanes*__builtin_popcount(bits<_CMP_GT_OQ>(x)); };
    for(int j=0;j<n;j++){
        const Face &v=f[j];
        a.reset(model,v);
        for(int t=1;t<10;t++) active+=skip(a.pre[t],t==9?10:16);
        int s=v.up;
        const auto &r=prof[s];
        float range=maximum(a.y,READ)-minimum(a.y,READ);
        for(int side=0;side<2;side++){
            int q=side?v.b:v.a,p=s?(side?v.a:v.b):v.c;
            int i=min(p,q),j2=max(p,q);
            V d=a.y-at(a.y,q),prev=d;
            bool loss=ahead(d,q);
            int old=0;
            float test=r.watch*((!s&&p<q)?.5f:1.f);
            int k=loss?1:p==9 || -maximum(d, READ^(1u<<q))<=test*range?2:4;
            for(;k<=3;k++){
                float u=i==p?v.xp[k-1]:v.xq[k-1],b=i==p?v.xq[k-1]:v.xp[k-1];
                V h=i?(a.pre[i]+(u-v.x[i])*model.a):model.start(u,j2==1?b:v.x[1]);
                for(int t=max(1,i)+1;t<10;t++){
                    active+=skip(h,16);
                    h=model.step(h,t==j2?b:v.x[t]);
                }
                active+=skip(h,10);
                V y=apply(model.o,relu(h),V{});
                prev=d; d=y-at(y,q); old=k;
                if(!ahead(d,q) && (k!=1 ||
                    -maximum(d,READ^(1u<<q))>.01f*(maximum(d,READ)-minimum(d,READ))))break;
            }
            *z++=old;
            *z++=old==2 && !loss?0:max(0,old-1);
            *z++=!ahead(d,q);
            *z++=!loss;
            for(int l=0;l<10;l++) *z++=prev[l];
            for(int l=0;l<10;l++) *z++=d[l];
        }
    }
    *work=active;
}
