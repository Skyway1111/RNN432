// Independent recurrence over the last bin. Can expose the second free rank
// and return the pre-final law for postforecast substitutions.
#include "kernel.cpp"
namespace {
struct Cell {double p; State z;};
struct Stage {int n;double prob[L];State z[L];};
void component(const W &w,const Context &ctx,const Bands &b,const Node &node,
               int q,double peak,int r,int sign,const Options &opt,
               double *out,Cell *dump,Cost &c){
    Bin prior=group(node,0),first=sign?group(node,sign):prior;
    if(first.p<=0)return;
    Bin choices[P][L]={};double x[P];int size[P]={};
    for(int t=0;t<P;++t){
        int k=0;
        while(k<3 && t!=ctx.slot[k])++k;
        if(k<3 || t==q || t==r){
            x[t]=k<3?ctx.top[k]:(t==q?peak:node.cap);
            choices[t][0]={1.,x[t],0.};size[t]=1;
        }else{
            x[t]=t?prior.m:first.m;
            for(Bin a:node.bins)if(a.p>0 && (t || !sign || sign*a.m>0)){
                if(!t)a.p/=first.p;
                choices[t][size[t]++]=a;
            }
        }
    }
    c.setup+=P*L*4+2*L*8+32;c.branches++;
    Path p;
    if(opt.rank && !opt.ranker)backward(w,ctx,x,p,c);
    Stage stages[2]={};stages[0].n=1;stages[0].prob[0]=1;
    for(int t=0;t<P;++t){
        const Stage &a=stages[t&1];
        Stage &v=stages[1-(t&1)];v.n=size[t];
        for(int k=0;k<v.n;++k){
            Bin u=choices[t][k];
            v.prob[k]=u.p;
            State h={};
            for(int j=0;j<a.n;++j){
                State y={};relu(w,a.z[j],u,opt.degree,y,c);
                if(a.n==1)h=y;
                else{outer(y,1.);add(h,y,a.prob[j]);c.gate+=D+D*(D+1)+4;}
            }
            if(a.n>1){outer(h,-1.);c.gate+=D*(D+1)/2;}
            sym(h);
            reduce(w,h,v.z[k],opt,p,t,c);
            ++c.states;
        }
    }
    Stage &v=stages[1];
    for(int k=0;k<v.n;++k){
        double pcell=first.p*node.p*v.prob[k],val[3];
        finalprob(w,v.z[k],ctx,b,opt,p,val,c);
        if(dump){dump[k].p=pcell;dump[k].z=v.z[k];}
        for(int i=0;i<3;++i)out[i]+=val[i]*pcell;
    }
}
}
extern "C" void profile(const W *w,int n,const Context *ctx,int m,const Node *tab,const double *peak,
                        const Options *opt,double *out,Cell *dump,Cost *cost){
    for(int a=0;a<n;++a){
        const Context &x=ctx[a];int loc[6],ix=0;
        Cost c;
        Bands b=bands(x,c);
        for(int i=0;i<P;++i)if(i!=x.slot[0]&&i!=x.slot[1]&&i!=x.slot[2])loc[ix++]=i;
        for(int q=0;q<6;++q)for(int j=0;j<(peak?5:1);++j){
            int r=peak?loc[(q+j+1)%6]:-1;
            for(int i=0;i<m;++i){
                const auto &v=tab[a*m+i];double value=peak?peak[a*m+i]:v.cap;
                bool split=loc[0]==0 && loc[q]!=0 && r!=0 && v.cap>0;
                for(int k=0;k<=int(split);++k){
                    Cell *dest=dump?dump+(((a*6+q)*m+i)*2+k)*L:nullptr;
                    component(*w,x,b,v,loc[q],value,r,split?2*k-1:0,*opt,out,dest,c);
                }
            }
            out+=3;
        }
        cost[a]=c;
    }
}

extern "C" void decode(const W *w,int n,const Context *ctx,const State *z,double *out){
    Options opt{0,0,0,10,0,0};Path p={};Cost c;
    for(int i=0;i<n;++i){
        Bands b=bands(ctx[i],c);
        finalprob(*w,z[i],ctx[i],b,opt,p,out+3*i,c);
    }
}
