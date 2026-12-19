"""Sign assignment and propagation of the two gradient candidates."""
import numpy as np
from law import adjoint, orient, folded, PAIRS, EYE
from engine import edges


class Boundary:
    def __init__(self,w):
        e=edges(w)
        self.J=e[:,6:]
        self.p=e[:,2]
        self.i=e[:,0].astype(int)%3
        self.dead=e[:,0]>=3
        self.G=(np.eye(3)[self.i]*self.p[:,None]).T@self.J

    def masses(self,T):
        """Fold centered Gaussian parameter displacements at all active ties."""
        v=np.einsum('...ij,ij->...i',self.J@T,self.J)
        rates=np.sqrt((2/np.pi)*np.maximum(v,0))*self.p
        return rates@np.eye(3)[self.i]


def folded_covariance(c):
    s=np.sqrt(np.maximum(c.diagonal(axis1=-2,axis2=-1),0))
    d=s[...,None]*s[...,None,:]
    rho=np.clip(c/np.maximum(d,1e-50),-1,1)
    return 4/np.pi*d*(np.sqrt(1-rho*rho)+rho*np.arcsin(rho))


def transport(F,V):
    return ((F@V)@F.swapaxes(-1,-2)).sum(axis=-3)


def improve(linear,K,start,floor=0.,passes=4):
    """Maximize d·linear − dᵀKd over signs, keeping a fraction of the linear maximum."""
    d=start.copy()
    idx=np.arange(32)
    K[:,idx,idx]=0
    minimum=floor*np.abs(linear).sum(1)
    value=(linear*d).sum(1)
    for _ in range(passes):
        moved=0
        for i in range(32):
            loss=2*d[:,i]*linear[:,i]
            hit=(loss<4*d[:,i]*np.einsum('ij,ij->i',K[:,i],d)) & (value-loss>=minimum)
            if hit.any():
                value[hit]-=loss[hit]
                d[hit,i]*=-1
                moved+=1
        if not moved:
            break
    return d


def shield(F,U,sd,pair,keep=.9,penalty=.25):
    # Divide the other arcs' Gram by typical normal speed before combining.
    mask=U.i!=pair
    B=U.J[mask]
    grad=np.einsum('i,kij->kj',U.G[pair],F)*sd
    if not len(B):
        return orient(grad)
    A=F*sd[:,None]
    speed=np.linalg.norm(B@A.mean(0),axis=1)
    gram=B.T@((U.p[mask]/speed.clip(min=1.e-20))[:,None]*B)
    K=A.swapaxes(1,2)@gram@A
    norm=np.trace(K,axis1=1,axis2=2)
    K*= (penalty*np.abs(grad).sum(1)/norm.clip(min=1e-30))[:,None,None]
    return improve(grad,K,orient(grad),keep)


def draw_normals(cov,x):
    v,q=np.linalg.eigh(cov)
    return (x[:,:len(v)]*np.sqrt(np.maximum(v[::-1],0)))@q[:,::-1].T


def atoms(w):
    """Interior score/order gradients of rank-one final cones."""
    from engine import pairs
    mass=pairs(w,w).sum((1,2,3))[2:]
    a=w[:4]
    o=w[20:].reshape(3,4)
    rays=np.concatenate([np.eye(4),np.maximum([-a,a],0)])
    score=rays@o.T
    J=np.zeros((6,3,32))
    for k in range(3):
        J[:,k,20+4*k:24+4*k]=rays
        J[4,k,:4]=-o[k]*(a<0)
        J[5,k,:4]=o[k]*(a>0)
    return mass,score,J


def atom_flux(w,cov):
    """Expected signed response across each positive-area readout jump."""
    from scipy.special import ndtr
    m,z,J=atoms(w)
    f=np.zeros((3,32))
    for i,(a,b) in enumerate(PAIRS):
        c=3-a-b
        x=z[:,a]-z[:,b]; j=J[:,a]-J[:,b]
        y=z[:,a]-z[:,c]; l=J[:,a]-J[:,c]
        vx=((j@cov)*j).sum(1).clip(min=1e-36)
        beta=((j@cov)*l).sum(1)/vx
        vy=(((l@cov)*l).sum(1)-beta**2*vx).clip(min=1e-36)
        above=ndtr((y-beta*x)/np.sqrt(vy))
        f[i]=(m*above*np.exp(-.5*x*x/vx)/np.sqrt(2*np.pi*vx))@j
    return f


def finite(w,center,spread,delta,draws):
    """Expected signed and unsigned changes including moving cones."""
    from engine import pairs
    x=draw_normals(center,draws[:,:32])
    v=draw_normals(spread,draws[:,32:])
    return pairs(w+x-.5*(delta+v),w+x+.5*(delta+v)).mean(0)
