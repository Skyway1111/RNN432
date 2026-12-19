"""Development only. No target identifiers or measured accuracies."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import betaincinv, ndtri, ndtr
import data, area

data.RAW = Path("data/models.npz")
TMP = Path(__file__).resolve().parent / ".tmp"

def dev(count=16, root=2420000):
    return data.models(count, root)

def proxy(w, blocks=32):
    """Uncalibrated average using independent placements and exact rank centerlines."""
    seq = []
    for j in range(blocks):
        a = area.block(range(8), 2420100+j, raw=True, near=0,
                       priority=[0,2,1,0,2,1,0])
        x, weight = a
        x[:,18:] = weight[:,None]
        y,_,_ = area.solve(w,x,18_000_000,4)
        assert (y[...,2]==len(x)).all()
        seq.append(y[...,0])
    return np.mean(seq,axis=0)

def score(y,p,n=1):
    return np.mean((y-p)**2,axis=(0,2)) / np.mean(p*(1-p),axis=(0,2)) * (900000*n//2880)

def pairgrid(blocks,seed,ratio=1.,layout=0):
    rng=np.random.default_rng(seed)
    a,k=np.triu_indices(10,1)
    left=np.tile(a,blocks*2)
    incoming=np.tile(k,blocks*2)
    m=len(left)
    low=np.arange(m)//45%2==0
    rows=np.arange(m)
    slots=np.ones((m,10),bool)
    slots[rows,left]=slots[rows,incoming]=False
    slots=rng.permuted(np.nonzero(slots)[1].reshape(-1,8),axis=1)
    anchor=slots[:,0]
    v=np.array([(rng.permutation(m)+.5)/m for _ in range(9)])
    f=betaincinv(7,4,v[0])
    H=ndtr(4.25)
    t=v[1]**(1/3)
    r=np.where(low,1/ratio,ratio)
    h=1+r
    p=r/h
    u=v[2]
    # total ∫ min(1,h*s)-s/h ds = (h-1)/h. CDF in first piece = (h+1)*s^2/2.
    s=np.where(u < (h+1)/(2*h*h),np.sqrt(2*u/(h+1)),h-np.sqrt(r*r+2*r*(1-u)))
    c=1-t
    z=c+t*s
    l=c+t*s/h
    b=c+t*np.minimum(1,s*h)
    if layout==1: # no cut, equal mixture of upper and lower pair lines
        z=c+t*u
        l,b=c,np.ones(m)
        p=.5*np.ones(m)
    c,z,l,b=[np.where(low,1-X,Y) for X,Y in [(c,c),(z,z),(b,l),(l,b)]]
    def tr(d): return ndtri(H*(f+(1-f)*d))
    x=np.empty((m,10))
    x[rows,anchor],x[rows,left],x[rows,incoming]=tr(c),tr(z),tr(l)
    x[rows,slots[:,1]]=ndtri(H*f)
    lower=np.cumprod(v[3:].T**(1/np.arange(6,0,-1)),axis=1)
    x[rows[:,None],slots[:,2:]]=ndtri((H*f)[:,None]*lower)
    idx=np.stack([np.where(low,anchor,left),np.where(low,left,incoming),incoming],axis=1)
    Z=H*(1-f)*(b-l)
    weight=p/(blocks*45)
    tab=np.column_stack([x,idx,np.zeros((m,3)),Z,tr(b),np.tile(weight[:,None],(1,4))])
    side=(z-l)/(b-l)
    labels=np.column_stack([np.where(low,left,incoming),np.where(low,incoming,left)])
    return tab, labels, side, weight

def exam(w,p,n,layout,ratio,reps):
    scores=[]
    for h in range(reps):
        x,*_=pairgrid(n,2421000+h,ratio,layout)
        y,_,t=area.solve(w,x,5_000_000*n,4)
        assert (y[...,2]==len(x)).all()
        error=score(y[...,0],p,n)
        scores.append([*error,y[...,1].mean()/n/1e6,y[...,1].max()/n/1e6,
                       y[...,10].mean()/len(x),t/p.size/n*1e-3])
    print('pair',n,layout,ratio,'mean',np.mean(scores,0).round(3),'sd',np.std(scores,0).round(3),flush=True)

if __name__=='__main__':
    quick='quick' in sys.argv
    w=dev(2 if quick else 16)
    target=TMP/('consensus-%s.npy'%w.shape[2])
    if target.exists():
        p=np.load(target)
    else:
        p=proxy(w,4 if quick else 48)
        np.save(target,p)
    print('proxy means',p.mean((0,2)),flush=True)
    for n in (1,2,4,8):
        baseline=area.solve(w,area.geometry(n),900_000*n,0)[0]
        print(n,'area',score(baseline[...,0],p,n),flush=True)
        if quick and n>1: break
        for layout,ratio in [(0,1),(0,.5),(0,2),(1,1)]:
            exam(w,p,n,layout,ratio,3 if quick else (48//n))
