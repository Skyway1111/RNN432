"""Relabeling- and rescaling-invariant descriptions of a 432-weight learner."""
import numpy as np
from scipy.special import softmax
def unpack(w): w=np.asarray(w,float); return w[...,:16],w[...,16:272].reshape(*w.shape[:-1],16,16),w[...,272:].reshape(*w.shape[:-1],10,16)
def run(w,x):
    """Centered logits (models, rows, 10)."""
    a,R,O=unpack(w); h=np.zeros((len(w),len(x),16))
    for v in x.T: h=np.maximum(h@R.swapaxes(1,2)+v[None,:,None]*a[:,None],0)
    z=h@O.swapaxes(1,2); return z-z.mean(-1,keepdims=True)
I=np.eye(10)
g=np.random.default_rng(77)
PROBE=g.standard_normal((512,10)); Y=PROBE.argsort(1)[:,-2]
PAIR=np.array([2*I[p]+I[q] for p in range(10) for q in range(10) if p!=q])
def families(w):
    n=len(w); a,R,O=unpack(w); O=O-O.mean(1,keepdims=True)
    P=run(w,np.r_[I,-I])                      # lone pulses, both signs
    pos,neg=P[:,:10],P[:,10:]
    dia=np.concatenate([np.einsum("ntt->nt",pos),np.einsum("ntt->nt",neg)],1)   # does a pulse vote for its own slot
    size=np.concatenate([np.linalg.norm(pos,axis=2),np.linalg.norm(neg,axis=2)],1)
    F=run(w,PROBE); C=np.zeros((512,10)); C[np.arange(512),Y]=1; C-=C.mean(1,keepdims=True)
    ce=-np.log(softmax(F,-1)[:,np.arange(512),Y]).mean(1)
    G=np.linalg.norm(O,axis=1); up=a>0
    # units as detectors: signed input gain times readout, sorted within sign
    gp=np.sort(np.where(up,abs(a)*G,0),1)[:,::-1][:,:8]; gn=np.sort(np.where(up,0,abs(a)*G),1)[:,::-1][:,:8]
    # canonical recurrence: influence of j on i, input-gain gauge; paths split by the sign of the two units
    U=R*(abs(a)[:,None,:]*0+1); path={}
    for s,mi in(("p",up),("n",~up)):
        for t,mj in(("p",up),("n",~up)):
            v=(abs(a)*mj)[:,None,:]*R*(mi*1.)[:,:,None]           # activity unit j sends to i after a unit pulse
            path[s+t]=np.stack([(np.maximum(v,0).sum(2)*G).sum(1),(np.maximum(-v,0).sum(2)*G).sum(1)],1)
    # lone-pulse memory: state norm left, seen through the readout, by lag
    return {"loss":np.c_[ce],"own-slot votes":dia,"pulse sizes":size,"unit gains":np.c_[gp,gn,up.sum(1)],
            "sign paths":np.concatenate(list(path.values()),1),"spectrum":np.sort(abs(np.linalg.eigvals(R)),1)[:,::-1],
            "pulse map":P.reshape(n,-1),"pair map":run(w,PAIR).reshape(n,-1),"function on 512 inputs":F.reshape(n,-1)}
def ridge(X,y,grp,folds=8,lams=10.**np.arange(-3,5),std=True):
    """Kernel ridge, whole groups held out, penalty chosen inside each training part."""
    u=np.unique(grp); f=np.random.default_rng(3).permutation(len(u))%folds; fo=f[np.searchsorted(u,grp)]
    pred=np.empty(len(y))
    X=(X-X.mean(0))/((X.std(0)+1e-12) if std else 1.); K=X@X.T; K/=np.trace(K)/len(K)
    def fit(tr,te,l): m=y[tr].mean(); return m+K[np.ix_(te,tr)]@np.linalg.solve(K[np.ix_(tr,tr)]+l*np.eye(len(tr)),y[tr]-m)
    for k in range(folds):
        te=np.where(fo==k)[0]; tr=np.where(fo!=k)[0]; e=[]
        inn=(fo[tr]+(fo[tr]>k)*-1)%4
        for l in lams: e.append(sum(((fit(tr[inn!=q],tr[inn==q],l)-y[tr[inn==q]])**2).sum() for q in range(4)))
        pred[te]=fit(tr,te,lams[int(np.argmin(e))])
    return pred
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
