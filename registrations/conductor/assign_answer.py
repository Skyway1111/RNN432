from assign import *
from scipy.special import softmax
def draw(seed,n,case):
    x=np.random.default_rng(seed).normal(size=(n,10))
    if case=='iid':return x
    a=np.argsort(x,axis=1)
    prev=np.sort(a[:,:8],axis=1)
    lead=a[:,8:] if case=='up' else a[:,8:][:,::-1]
    return np.take_along_axis(x,np.column_stack([prev,lead]),axis=1)
def monitor(p,x,unit):
    a,r,o=w=field.unpack(p,16,10)
    h=field.states(w,x)[0]
    z=h[-1]@o.T
    pre=h[-2]@r[unit]+a[unit]*x[:,-1]
    beta=-r[unit,unit]
    raw=(pre+beta*h[-2,:,unit]).clip(0)-h[-1,:,unit]
    top=np.argmax(z,1)
    y=np.argsort(x,axis=1)[:,-2]
    basis=o[:,unit][None,:]
    edit=(z+raw[:,None]*basis).argmax(1)
    mu=x[:,:8].max(1).clip(min=0.)
    old=(x[:,8]-mu).clip(0.)
    near=x[:,9]-mu-old
    inc=lambda q: a[unit]*((near+q*old).clip(0.)-near.clip(0.))
    extra=np.sign(a[unit])*h[-2,:,unit]*beta
    v=[inc(beta),inc(1.),beta*a[unit]*old,extra,np.zeros_like(old)]
    shift=(o[8,unit]-o[9,unit])*raw
    y0=(z[:,8]-z[:,9])
    def score(v):
        err=(o[8,unit]-o[9,unit])*(v-raw)
        alt=(z+v[:,None]*basis).argmax(1)
        change=top!=edit
        ask=top!=alt
        return np.array([(v-raw)@(v-raw),err@err,np.sum(ask),np.sum(change&(alt==edit)),np.sum((shift*err)>0)])
    info=[len(x),sum(top==y),sum(edit==y),sum(top!=edit),sum((edit==y)&(top!=edit)),sum((top==y)&(top!=edit)),sum((top!=edit)&(top!=y)&(edit!=y)),raw@raw,shift@shift,shift.sum(),sum(edit==8),sum(top==8),sum((shift>0)&(top!=edit)),sum(y==9),sum(y==8)]
    return np.array(info),np.stack([score(q) for q in v])
def archive(name,steps=(16384,32768,65536),n=2048,seeds=range(80),small=False):
    a,t=read(name)
    W,_=load(name)
    trial={}
    for step in steps:
        ix=np.flatnonzero(t==step)[0]
        identity=np.where(a['a'][:,ix]>0,a['inc'][:,ix],np.inf).argmin(1)
        ok=(a['diag'][np.arange(len(identity)),ix,identity]>.5)&(a['e'][np.arange(len(identity)),ix,identity]<.1)
        for k in ('iid','up','down'):
            x=draw(877092,n,k)
            L=[];R=[]
            for s in seeds:
                l,r=monitor(W[s,ix].astype(float),x,identity[s])
                L.append(l);R.append(r)
            L=np.stack(L);R=np.stack(R)
            for m,pr in [(np.ones(len(L),bool),'all'),(ok[list(seeds)],'gate')]:
                l=L[m].sum(0);r=R[m].sum(0)
                print(step,k,pr,m.sum(),'accuracy before/after, chg/total, move 9, S>S |m|',np.round(np.r_[l[1:4],l[10]-l[11],l[9]]/l[0],4),'SSE',np.round(r[:,1]/l[8],3),'true F1',np.round(2*r[:,3]/(l[3]+r[:,2]),3),flush=True)
            trial[step,k]=L,R
    return trial
if __name__=='__main__':archive('N',seeds=range(4 if 'smoke' in sys.argv else 80))
