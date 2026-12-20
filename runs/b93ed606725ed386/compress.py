"""A positive 80-node rule obtained by matching low-frequency moments of the fine product."""
import numpy as np
from scipy.optimize import nnls
from numpy.polynomial.legendre import legvander

def basis(x,d):
    return legvander(2*x-1,d)*np.sqrt(2*np.arange(d+1)+1)

def compact(x,w,n,swap=False):
    # Smooth products at fixed sign. Favor the near A-B tie, test swapping that preference.
    f,r,t=x.T
    if swap: r,t=t,r
    f=(f-f.min())/(f.max()-f.min())
    a=basis(f,len(np.unique(f))-1)
    b=basis(r,8)
    c=basis(t,8)
    feat=np.einsum('ni,nj,nk->nijk',a,b,c)
    i,j,k=np.indices(feat.shape[1:])
    scale=(1+i*1.3)**2*(1+j)**2*(1+k*.67)**2
    scale[(j+k==0)|(i+j+k<=2)]*=.05
    mat=(feat/scale).reshape(len(w),-1).T
    target=mat@w
    active=[]
    err=target
    val=np.zeros(0)
    while np.count_nonzero(val)<n:
        score=err@mat
        score[active]=-np.inf
        active.append(int(np.argmax(score)))
        val,_=nnls(mat[:,active],target)
        err=target-mat[:,active]@val
    q=np.zeros_like(w)
    q[active]=val
    # Match every F mass exactly. No calibration on model responses.
    for y in np.unique(f):
        h=f==y
        q[h]*=w[h].sum()/q[h].sum()
    assert q.min()>=0 and np.isfinite(q).all()
    return q

def controls(x,q):
    out=[]
    for swap in [False,True]:
        v=np.zeros(len(x))
        for negative,size in [(True,32),(False,48)]:
            h=(q[3]>0)&((x[:,0]<.5)==negative)
            v[h]=compact(x[h],q[3,h],size,swap)
        out.append(v)
    # Flatten the fine positive gap masses but keep F and the same product support.
    flat=np.zeros(len(x))
    for y in np.unique(x[:405,0]):
        h=(q[3]>0)&(x[:,0]==y)
        flat[h]=q[3,h].mean()
    return ['compact','swap','flat','tieR','tieT','ties'],np.vstack([*out,flat,retie(x,q)])

def retie(x,q):
    from itertools import combinations
    # Force the closest new tie knot, match first three physical ratio moments.
    def change(col):
        knots=np.unique(x[:405,col])
        mat=basis(1-knots**2,8).T
        moments=q[3]@basis(1-x[:,col]**2,8)
        choices=[]
        for tail in combinations(range(1,9),3):
            ids=np.r_[0,tail]
            w=np.linalg.solve(mat[:4,ids],moments[:4])
            if w.min()>0:
                loss=np.linalg.norm((mat[:,ids]@w-moments)/np.arange(1,10)**2)
                choices.append((loss,ids,w))
        _,ids,w=min(choices,key=lambda z:z[0])
        p=np.zeros_like(knots)
        p[ids]=w
        return p
    r,t=map(change,[1,2])
    u=q[3,:405].reshape(5,9,9).sum((1,2))
    old=q[0,:405].reshape(5,9,9)
    r4,t4=old.sum((0,2)),old.sum((0,1))
    return np.array([np.pad(np.einsum('i,j,k->ijk',u,a,b).ravel(),(0,len(x)-405)) for a,b in [(r,t4),(r4,t),(r,t)]])
