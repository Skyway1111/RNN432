"""Nested upper-gap rules. Geometry and prices never see model outcomes."""
from itertools import product
from pathlib import Path
import os
import numpy as np
from numpy.polynomial.legendre import legvander, legroots
from scipy.special import ndtri
from oldgrid import PLACES, restricted, rule, splitgrid
from study import rng

HERE=Path(__file__).resolve().parent
TMP=Path(os.environ['TMPDIR'])

def extension(b):
    # Orthogonality of P4 * S5 against all powers through 4 determines S5.
    coarse,w=rule(4,2,b)
    z,a=rule(16,2,b)
    v=legvander(2*z-1,5)
    mat=v[:,:5].T @ ((a*np.prod(z[:,None]-coarse,axis=1))[:,None]*v)
    roots=(legroots(np.r_[np.linalg.solve(mat[:,:5],-mat[:,5]),1])+1)/2
    x=np.sort(np.r_[coarse,np.real_if_close(roots)])
    fine=np.linalg.solve(legvander(2*x-1,8).T,a@legvander(2*z-1,8))
    assert np.isrealobj(x) and x[0]>0 and x[-1]<1 and min(fine)>0
    np.testing.assert_array_equal(x[1::2],coarse)
    np.testing.assert_allclose(fine@legvander(2*x-1,13),a@legvander(2*z-1,13),atol=2e-13)
    coarse=np.zeros_like(x)
    coarse[1::2]=w
    mul=2*(1+x)/3 if b==2 else 1
    return x,coarse*mul,fine*mul

def fourth(neg,pos):
    return tuple(np.concatenate(t) for t in zip(restricted(neg,0.,.5),restricted(pos,.5,1.)))

def nodes():
    f,u=fourth(2,3)
    r,r4,r9=extension(2)
    t,t4,t9=extension(1)
    def tensor(v,a,b):
        return np.einsum('i,j,k->ijk',v,a,b).ravel()
    names=['base','R','T','RT','sparse']
    q=np.stack([tensor(u,a,b) for a,b in [(r4,t4),(r9,t4),(r4,t9),(r9,t9)]])
    q=np.vstack([q,q[1]+q[2]-q[0]])
    xyz=np.array(list(product(f,r,t)))
    for name,a,b in [('negative',3,3),('positive',2,4)]:
        x,w=fourth(a,b)
        old=xyz[:405,0]>=.5 if name=='negative' else xyz[:405,0]<.5
        new=x<.5 if name=='negative' else x>=.5
        more=np.array(list(product(x[new],r[1::2],t[1::2])))
        p=np.zeros(len(xyz))
        p[:405]=old*q[0,:405]
        xyz=np.vstack([xyz,more])
        q=np.vstack([np.pad(q,((0,0),(0,len(more)))),np.r_[p,tensor(w[new],r4[1::2],t4[1::2])]])
        names.append(name)
    names.append('F')
    q=np.vstack([q,q[-1]+q[-2]-q[0]])
    F,Z,V=xyz.T
    R=1-Z**2
    T=1-V**2
    c=np.column_stack([np.tile([0,1,2],(len(xyz),1)),-ndtri((1-F)*R*T),-ndtri((1-F)*R),ndtri(F)])
    np.testing.assert_allclose(q@np.column_stack([np.ones(len(F)),F,F**2,F**3,F<.5,R,T,R*T]),np.tile([1.,7/11,7*8/132,7*8*9/1716,176/1024,2/3,.5,1/3],(len(q),1)),atol=1e-13,rtol=0)
    return c,xyz,names,q

def audit():
    c,xyz,names,q=nodes()
    print('min,max nodes',c[:,3:].min(0),c[:,3:].max(0))
    for b in (2,1): print('Jacobi b, z, coarse, Kronrod',b,np.column_stack(extension(b)))
    for k,u in zip(names,q): print(k,(u!=0).sum(),u.min(),u.max(),sum(abs(u)),1/(u@u))
    v,a=splitgrid(4)
    old=c[(q[0]>0)&(c[:,5]>0)]
    prev=v[16*240::240]
    np.testing.assert_allclose(old,prev,atol=1e-13)
    np.testing.assert_allclose(q[0,(q[0]>0)&(c[:,5]>0)],a[16*240::240]*240,atol=1e-13)
    print('reproduced prior positive planes',len(prev))
if __name__=='__main__': audit()
