"""One incoming rank line per placement. The final column holds total row mass."""
from itertools import combinations
import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

H=4.5
TRIPLES=np.array(list(combinations(range(10),3)),int)

def locations(block,scheme="late"):
    a,b,k=TRIPLES.T
    # Half of the 20 costly early triples. Every pair among the first six occurs twice.
    cycle=np.isin(b-a,(1,4))
    early=np.where(k==5,cycle,cycle.astype(int)+np.isin(k-b,(1,4))+np.isin(k-a,(1,4))==1)
    keep=(k>=6)|(early==bool(block&1))
    if scheme=="all":
        keep[:]=True
    a,b,k=TRIPLES[keep].T
    wt=np.where((k<6)&(scheme!="all"),2.,1.)
    turn=(a+b+k+block)%2==1
    if scheme=="cyclic":
        turn=((b-a)*2>k)|(((b-a)*2==k)&(a%2==1))
        turn^=block%2==1
    if scheme!="all":
        turn^=(k<6)&((block//2+block)%2==1)
    if scheme in ("late","cyclic","shift","boost"):
        gap=np.minimum(b-a,9-b+a)
        twins=(k==9)&(np.isin(gap,[1,4])==bool(block&1))
        if scheme=="boost":twins=(k==9)
        if scheme=="shift":wt[k==9]=2/3
        else:wt[twins]=.5
        def double(z):return np.r_[z,z[twins]]
        a,b,k,wt=map(double,(a,b,k,wt))
        turn=np.r_[turn,~turn[twins]]
    idx=np.column_stack((np.where(turn,b,a),np.where(turn,a,b),k))
    assert wt.sum()==120 or np.isclose(wt.sum(),120)
    return idx,wt/120

def options(block,choices=48,seed=2424000,scheme='late',power=1.35):
    rng=np.random.default_rng([seed,block])
    pos,wt=locations(block,scheme)
    m=len(pos)
    count=choices*m
    ids=np.arange(count)
    idx=np.tile(pos,(choices,1))
    # Uniform marginal midpoints. Transform the earlier separation with exact Jacobian.
    q=np.stack([(rng.permutation(count)+.5)/count for _ in range(9)])
    f=betaincinv(7,4,q[0])
    gap=1-np.sqrt(1-q[1]**power)
    small=(1-gap)*q[2]
    weights=np.tile(wt,choices)*power*q[1]**(power-1)
    mask=np.ones((count,10),bool)
    mask[ids[:,None],idx]=False
    slots=rng.permuted(np.flatnonzero(mask).reshape(-1,7)%10,axis=1)
    x=np.empty((count,10))
    x[ids[:,None],idx]=np.c_[f+(1-f)*(small+gap),f+(1-f)*small,f]
    x[ids,slots[:,0]]=f
    x[ids[:,None],slots[:,1:]]=f[:,None]*np.cumprod(q[3:].T**(1/np.arange(6,0,-1)),axis=1)
    top=ndtr(H)
    table=np.column_stack([ndtri(top*x),idx,np.zeros((count,3)),top*(1-f),
                          np.full(count,H),np.tile(weights[:,None],(1,4))])
    return table.reshape(choices,m,22)

def build(indices,choices=48,seed=2424000,scheme='late',power=1.35):
    a=[]
    for block,index in enumerate(indices):
        rows=options(block,choices,seed,scheme,power)
        assert len(index)==rows.shape[1]
        a.append(rows[index,np.arange(len(index))])
    t=np.vstack(a)
    return t[np.argsort(t[:,12],kind='stable')]
