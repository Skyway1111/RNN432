"""Thin the gap product while keeping every marginal and all mixed terms through degree d."""
import numpy as np
from nodes import extension
from compress import basis

def thin(d):
    x,_,r=extension(2)
    y,_,t=extension(1)
    full=np.outer(r,t).ravel()
    i,j=np.indices((9,9))
    A=np.einsum('ir,js->rsij',basis(x,8),basis(y,8)).reshape(81,81)
    keep=((i*j==0)|(i+j<=d)).ravel()
    exact=A[keep]
    # Drop a node along a feasible null direction, minimizing drift in higher moments.
    penalty=A/((1+i)*(1+j)).ravel()[:,None]**2
    v=full.copy()
    while np.count_nonzero(v)>len(exact):
        active=np.flatnonzero(v>0)
        _,s,V=np.linalg.svd(exact[:,active],full_matrices=True)
        N=V[np.sum(s>1e-10):]
        P=N.T@N
        den=np.maximum(P,0)/v[active,None]
        ids=den.argmax(axis=0)
        step=P/den.max(axis=0).clip(min=1e-300)
        drift=(penalty@(v-full))[:,None]-penalty[:,active]@step
        k=np.sum(drift**2,axis=0).argmin()
        v[active]-=step[:,k]
        v[active[ids[k]]]=0
        assert v.min()>-1e-13
        v=np.maximum(v,0)
    np.testing.assert_allclose(exact@v,exact@full,atol=1e-10)
    return v.reshape(9,9)
