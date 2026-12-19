"""A local two-mode feedback law in residual logit coordinates."""
from functools import lru_cache
import ctypes as ct

import numpy as np
from scipy.special import k1, ndtr

from common import B, F64, I32, SIG, geometry, legendre, library

FACTOR = np.array([1.,1.,2.,2.,1.,1.,1.,1.])


def mv(x,y):
    return (x@y[...,None])[...,0]


def transpose(x):
    return x.swapaxes(-1,-2)


def outer(x,y):
    return x[...,None]*y[...,None,:]


def sym(q):
    return q[..., [0,1,1,2]].reshape(q.shape[:-1]+(2,2))


def entries(q):
    return q[..., [0,1,1],[0,0,1]]


def inverse(g):
    det=g[:,0,0]*g[:,1,1]-g[:,1,0]**2
    return g[:,::-1,::-1]*(SIG[:,None]*SIG)/det[:,None,None]


def derivatives(x):
    """Derivatives of ν_s=|a_s|(f R_ns−e R_ps)−s S."""
    K=np.zeros_like(x)
    K[:,:4]=x[:,[2,3,0,1]]
    J=-SIG[None,:,None]*K[:,None,:]
    for s in range(2):
        u,e,f=x[:,s],x[:,2],x[:,3]
        p,n=x[:,4+s],x[:,6+s]
        J[:,s,s]+=f*n-e*p
        J[:,s,2]-=u*p
        J[:,s,3]+=u*n
        J[:,s,4+s]-=u*e
        J[:,s,6+s]+=u*f
    return K,J


def hess_vec(x,T):
    """Sum_s Hessian(ν_s) T_s. T is (batch,2,8)."""
    out=np.zeros_like(x)
    for s,q in enumerate(SIG):
        w=T[:,s]
        u,e,f=x[:,s],x[:,2],x[:,3]
        p,n=x[:,4+s],x[:,6+s]
        out[:,:4]-=q*w[:,[2,3,0,1]]
        out[:,s]+=w[:,3]*n+f*w[:,6+s]-w[:,2]*p-e*w[:,4+s]
        out[:,2]-=w[:,s]*p+u*w[:,4+s]
        out[:,3]+=w[:,s]*n+u*w[:,6+s]
        out[:,4+s]-=w[:,s]*e+u*w[:,2]
        out[:,6+s]+=w[:,s]*f+u*w[:,3]
    return out


def basis(x,D):
    K,J=derivatives(x)
    DJ=J*D[:,None,:]
    G=DJ@transpose(J)
    dual=inverse(G)@DJ
    return K,J,G,dual


def recenter(x,D):
    """Newton projection in the Adam diagonal metric."""
    for _ in range(4):
        S,c,*_=geometry(x)
        if np.max(abs(c-SIG))<1e-13:
            break
        dual=basis(x,D)[3]
        x=x-mv(transpose(dual),S*(c-SIG))
    return x


@lru_cache(None)
def integrator(nr,nv):
    f=library('moments').moments
    f.argtypes=[ct.c_int]*3+[F64]*4+[I32,F64]
    f.restype=None
    rule=np.concatenate([*legendre(nr,0.,1.),*legendre(nv,0.,42.)])
    return f,rule


def moments(x,J,dual,kind,nr=10,nv=32):
    """Population gradient, per-example second moments for v and normal noise for m."""
    f,rule=integrator(nr,nv)
    out=np.empty((len(x),19))
    f(len(x),nr,nv,rule,*map(np.ascontiguousarray,(x,J,dual)),kind.astype(np.int32,copy=False,order='C'),out)
    return out[:,:8],out[:,8:16],sym(out[:,16:])


def cut_bias(S):
    """Signed E[u(sigmoid(S(x-y))−label)] per sign. Symmetric logistic moments."""
    # E exp(−Z²/(4S²))−1 to order S^-8. Z is logistic.
    a=-(np.pi/(2*S))**2
    return SIG*a*(1/3+a*(7/30+a*(31/126+a*127/360)))/(4*np.sqrt(np.pi))


@lru_cache(None)
def curves():
    # W=|Z| sqrt(T), T~Gamma(3/2,1), Z~N(0,1). Density via the product integral.
    w,m=legendre(160,0.,42.)
    m*=4*w*k1(np.sqrt(2)*w)/np.pi
    t=np.linspace(-30.,19.,12000)
    a=np.exp(t[:,None]*.5)*w[None,:]
    k=(a+2*np.log1p(np.exp(-a))-2*np.log(2.))@m
    ell=(a/np.tanh(.5*a)-2)@m
    return t,k,ell


def curve(v,j):
    t,k,ell=curves()
    return np.where(v<1.e-6,np.maximum(v,0.)*(.375 if j==0 else .25),
                    np.interp(np.log(np.maximum(v,1.e-16)),t,k if j==0 else ell))


def feedback(V,k,which='m'):
    """Noise increase divided by κ/B, including dependence between signs."""
    v=np.diagonal(V,axis1=-2,axis2=-1)
    extra=curve(v,0)
    coupled=(k>=3)&(k<=6) if which=='m' else (k==5)|(k==6)
    cross=np.zeros(len(k))
    if coupled.any():
        rho=np.where(k[coupled]%2==1,-1.,1.)
        z=v[coupled].sum(-1)-2*rho*V[coupled,0,1]
        cross[coupled]=rho*(extra[coupled].sum(-1)-curve(z,1))*.5
    if which=='m':
        paired=(k==8)|(k==10)|(k>=11)
        if paired.any():
            extra[paired]=curve(v[paired]*4,1)*np.where(k[paired,None]==10,.5,.25)
            if np.any(k>=11):
                extra[k>=11]*=np.array([0.,4.,1.,.25,0.])[k[k>=11]-11,None]
        extra[k==9]*=.5
        extra[k==1]=0.
    else:
        extra[k==2]=0.
    return np.stack([extra[:,0],cross,cross,extra[:,1]],axis=1).reshape(-1,2,2)


def modes(G,kappa,rate,beta):
    """Stationary covariance multiplier and lag operators in each eigenbasis."""
    g,O=np.linalg.eigh(G)
    d=rate[:,None]*kappa*g
    b=beta[:,None,None]
    r=1-(1-beta[:,None])/(1+beta[:,None])*d
    a=(1+beta[:,None])*r
    scale=rate[:,None]*(1-beta[:,None])*g
    den=(1-b*b)*(1-outer(r,r))+b/(1-b*b)*(a[:,:,None]-a[:,None,:])**2
    bad=(abs(r)>=1).any(1)
    gain=outer(scale,scale)/np.where(bad[:,None,None],1.,den)
    lag=(a[:,:,None]-b*a[:,None,:])/(1-b*b)
    lag2=a[:,:,None]*lag-b
    return O,gain,lag,lag2,d,bad


def apply(op,Q,lag=1.):
    O,gain=op[:2]
    return O@((gain*lag)*(transpose(O)@Q@O))@transpose(O)


def stationary(op,kappa,Q,k,old,offset,adapt):
    extra=kappa[:,:,None]/B
    v=old.copy()
    eff=Q.copy()
    diff=np.zeros(len(v))
    active=np.arange(len(v))
    # A few pairs near the multiplicative threshold need much longer than ordinary rows.
    for j in range(640 if adapt else 1):
        if adapt:
            eff[active]=Q[active]+extra[active]*feedback(v[active]+offset[active],k[active])
        vv=apply((op[0][active],op[1][active]),eff[active])
        diff[active]=np.max(abs(vv-v[active]),axis=(1,2))/np.maximum(np.trace(vv,axis1=1,axis2=2),1.e-9)
        v[active]=vv
        active=active[diff[active]>1.e-6]
        if not len(active):
            break
    data=np.stack([v,apply(op,eff,op[2]),apply(op,eff,op[3])],1)
    return data,diff if adapt else np.zeros(len(v))


def field(x,D,eta,beta,k,old,mode='full',nr=10,nv=32):
    S=geometry(x)[0]
    K,J,G,dual=basis(x,D)
    kappa=1/(8*np.sqrt(np.pi)*S)
    op=modes(G,kappa,eta,beta)
    m=np.zeros_like(k) if mode=='independent' else k
    F,Q,C=moments(x,J,dual,np.where(m>=11,8,m),nr,nv)
    # For D/V the quadrature integrates g - J^T u r. Subtract its own mean.
    bias=cut_bias(S)
    mu0=mv(dual,F)
    rawm=mu0-np.where(m[:,None]==1,bias,0.)
    rawv=F-np.where(m[:,None]==2,mv(transpose(J),bias),0.)
    C-=outer(rawm,rawm)*np.where((m>=3)&(m<=6),2.,np.where(m==10,2.,1.))[:,None,None]
    C[m==9]*=.5
    Q-=rawv**2*np.where((m==5)|(m==6),2.,1.)[:,None]
    offset=-(mu0+.001*mv(dual,x/D))/kappa
    if mode=='flow':
        V=np.zeros_like(C)
        cov=np.repeat(V[:,None],3,axis=1)
        resid=np.zeros(len(V))
    else:
        cov,resid=stationary(op,kappa,C/B,m,old,outer(offset,offset),mode!='nofeedback')
        V=cov[:,0]
    T=V@dual
    scale=K*np.trace(V,axis1=1,axis2=2)[:,None]/S
    pure=hess_vec(x,T)-scale-mv(transpose(J),mv(T,K))/S
    force=F.copy()
    if mode not in ('flat','nohessian'):
        force+=kappa*pure
    if mode not in ('flat','noslope'):
        force+=.5*kappa*scale
    # A small center offset makes mean velocity tangent despite weight decay.
    center=-(mv(dual,force+.001*x/D))/kappa
    force+=kappa*mv(transpose(J),center)
    coeff=kappa[:,:,None]**2*V
    if mode not in ('nofeedback','flow'):
        coeff+=kappa[:,:,None]/B*feedback(V+outer(center,center),m,'v')
    v=force**2+Q/B+((coeff@J)*J).sum(1)
    bad=op[-1]|(np.diagonal(V,axis1=1,axis2=2)<-1.e-12).any(1)|(v<=0).any(1)
    return force,v,center,cov,dual,J,bad,op[-2],resid


def error(mean,V):
    # Near ±1 the absolute arctangent displacement is |c-s|/2.
    sd=np.sqrt(np.maximum(1.e-30,np.diagonal(V,axis1=-2,axis2=-1)))
    z=mean/sd
    folded=(2*ndtr(z)-1)*mean+sd*np.sqrt(2/np.pi)*np.exp(-.5*z*z)
    return folded.sum(-1)/(4*np.pi)
