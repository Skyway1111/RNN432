"""Active-margin response to routing in the optimizer."""
from typing import NamedTuple
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from az import field, jumps
from engine import schedule, edges, flux

PAIRS = ((0,1),(0,2),(1,2))
EYE = np.eye(32)


def grid(seed,n):
    return ndtri(qmc.Sobol(3,scramble=True,seed=seed).random_base2(n))


class Stats(NamedTuple):
    mean: np.ndarray
    cov: np.ndarray
    gn: np.ndarray
    smooth: np.ndarray
    gates: np.ndarray
    strip: np.ndarray
    simple: np.ndarray


def stats(w,x,ngate=512):
    """Example covariance and Hessian components, in input, recurrence, output order."""
    n=len(x)
    net=field.unpack(w,4,3)
    a,r,o=net
    h,p=field.states(net,x)
    J=np.zeros((n,4,20))
    s=np.zeros((32,32))
    y=x.argsort(1)[:,1]
    e=p-np.eye(3)[y]
    D3=(e@o)*(h[3]>0)
    D2=(D3@r)*(h[2]>0)
    for t,downstream in enumerate((D2,D3,e)):
        if t:
            J=r@J
            for j in range(4):
                J[:,j,4+4*j:8+4*j]+=h[t]
        J[:,:,:4]+=x[:,t,None,None]*np.eye(4)
        J*=h[t+1,:,:,None]>0
        k,l=(4,20) if t<2 else (20,32)
        s[k:l,:20]+=(downstream.T@J.reshape(n,80)).reshape(l-k,20)
    s=(s+s.T)/n
    j=np.zeros((n,3,32))
    j[:,:,:20]=o@J
    for k in range(3):
        j[:,k,20+4*k:24+4*k]=h[3]
    g=np.einsum('ni,nij->nj',e,j)
    mu=g.mean(0)
    g-=mu
    c=g.T@g/n
    simple=np.stack([j[:,a].mean(0)-j[:,b].mean(0) for a,b in PAIRS])
    z=h[3]@o.T
    gap=z.max(1)-np.partition(z,1,axis=1)[:,1]
    mask=gap>0
    strip=np.zeros((3,32))
    if mask.any():
        cut=np.quantile(gap[mask],1/16)
        for k,(a,b) in enumerate(PAIRS):
            ix=mask & (gap<=cut) & (z[:,3-a-b]<np.minimum(z[:,a],z[:,b]))
            strip[k]=(j[ix,a]-j[ix,b]).sum(0)/(2*n*cut)
    j-=np.einsum('ni,nij->nj',p,j)[:,None]
    j*=np.sqrt(p)[:,:,None]
    flat=j.reshape(3*n,32)
    H=flat.T@flat/n
    jump=np.zeros((32,32))
    if ngate:
        u=x[:ngate];v=h[:,:ngate]
        for t in (1,2):
            b,l,f=jumps.boundaries(net,u,v,t)
            jump[:20,:20]+=b.T@((l*f)[:,None]*b)/len(u)
    return Stats(mu,c,H,s,jump,strip,simple)


def orient(x):
    return np.where(x>=0,1,-1).astype(np.int8)


def bounded(H,D,negative=-.003,positive=10.):
    """Cap the step-scaled eigenvalues in the Adam stability range."""
    d=np.sqrt(D)
    v,q=np.linalg.eigh(H*d*d[:,None])
    q/=d[:,None]
    return (q*np.clip(v,negative,positive))@q.T


class Law(NamedTuple):
    mu: np.ndarray
    C: np.ndarray
    H: np.ndarray
    A: np.ndarray
    B: np.ndarray
    decay: np.ndarray
    w: np.ndarray


def forecast(state,t,n,design,block=16,mode='full',freeze=False):
    w,m,v=state.copy()
    rows=[]
    for k,(eta,im,iv) in enumerate(schedule(t,n)):
        if k%block==0:
            s=design(w,k)
            H=dict(gn=s.gn,full=s.gn+s.smooth+s.gates,diag=np.diag(s.gn.diagonal()),fisher=s.cov)[mode]
            D=eta*im/(np.sqrt(v*iv)+1e-8)
            H=bounded(H,D)
            base=w.copy()
        mu=s.mean if freeze else s.mean+H@(w-base)
        var=s.cov/1024
        if not freeze:
            m=.9*m+.1*mu
            v=.999*v+.001*(mu**2+np.diag(var))
        scale=np.sqrt(v*iv)
        A=eta*im/(scale+1e-8)
        B=A*m*iv/(2*np.maximum(scale,1e-30)*(scale+1e-8))
        decay=1-.001*eta
        if not freeze:
            w=decay*w-A*m
        rows.append((mu,var,H,A,B,decay,w))
    return Law(*map(np.array,zip(*rows)))


def adjoint(law,terminal):
    """Derivative of a terminal functional with respect to each batch mean gradient."""
    w=terminal
    m=v=0.
    q=[]
    for k in range(len(law.A)-1,-1,-1):
        m=m-law.A[k]*w
        v=v+law.B[k]*w
        u=.1*m+.002*law.mu[k]*v
        q.append(u)
        w=law.decay[k]*w+u@law.H[k]
        m=.9*m
        v=.999*v
    return np.stack(q[::-1])


def advance(law,delta):
    """Tangent solution for given gradient perturbations, including recovery."""
    w=np.zeros((*delta.shape[1:-1],32))
    m=v=0.
    for k in range(len(law.A)):
        g=w@law.H[k]
        if k<len(delta):
            g+=delta[k]
        m=.9*m+.1*g
        v=.999*v+.002*law.mu[k]*g
        w=law.decay[k]*w-law.A[k]*m+law.B[k]*v
    return w


def folded(law):
    return 2*np.sqrt(np.maximum(law.C.diagonal(axis1=-2,axis2=-1),0)/np.pi)
