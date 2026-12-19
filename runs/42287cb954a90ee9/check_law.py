"""Polar integration, derivative, covariance and discretization checks for the decision law."""
import argparse

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import expit

from common import AGE, ARMS, CACHE, HERE, NAMES, PERM, SIG, decode, encode, geometry, legendre, rate
import law
from forecast import forecast


def coeff(x,a,b):
    """Independent ray derivative by backpropagation through the two ReLUs."""
    R=x[4:].reshape(2,2)
    t=a[:,None]*SIG
    h0=np.maximum(0,t*x[:2])
    end=np.maximum(0,h0@R.T+b[:,None]*x[:2]*SIG)
    w=-SIG*x[2:4]
    z=end@w
    delta=(end>0)*w
    g=np.column_stack([delta*b[:,None]*SIG+np.maximum(t,0)*(delta@R),
                       -end*SIG,(delta[:,:,None]*h0[:,None,:]).reshape(-1,4)])
    return abs(z),g*np.sign(b-a)[:,None]


def polar(x,J,dual):
    S,_,lo,hi,_=geometry(x)
    knots=[0,2*np.pi]
    for s in range(2):
        for r in [0.,lo[s],hi[s],SIG[s]]:
            for a,b in [(SIG[s],r),(r,SIG[s])]:
                for u in [1,-1]:
                    knots.append(np.arctan2(u*b,u*a)%(2*np.pi))
    knots=np.unique(knots)
    t,w=legendre(64,0.,1.)
    da=np.diff(knots)[:,None]
    ang=(knots[:-1,None]+t*da).ravel()
    weights=(da*w).ravel()/(2*np.pi)
    a,b=np.cos(ang),np.sin(ang)
    base=coeff(x,a,b)
    r,rw=legendre(112,0.,1.)
    def integrate(h,g=None):
        v,p=h
        z=v if g is None else np.maximum(v,g[0])
        upper=np.minimum(11.,48./np.maximum(z,1e-12))
        y=upper[:,None]*r
        wt=rw*y*y*np.exp(-y*y/2)*expit(-v[:,None]*y)
        if g is None:
            return (weights*upper*wt.sum(1))@p
        wt*=y*expit(-g[0][:,None]*y)
        return (p.T*(weights*upper*wt.sum(1)))@g[1]
    F,Q=integrate(base),integrate(base,base)
    result={0:(F,np.diag(Q),dual@Q@dual.T)}
    for key,pair in {
       1:(S[0]*abs(a-b),J[(a<0).astype(int)]*(np.sign(a-b)*abs(a))[:,None]),
       3:coeff(x,-a,-b),4:coeff(x,-np.where(a*b>0,b,a),-np.where(a*b>0,a,b)),
       8:coeff(x,b,a)
    }.items():
        cross=integrate(base,pair)
        M=Q+cross+cross.T+integrate(pair,pair)
        M*=1 if key==1 else .25 if key==8 else .5
        result[key]=(F,np.diag(Q),dual@M@dual.T)
        if key==1:
            result[2]=(F,np.diag(M),dual@Q@dual.T)
        if key in (3,4):
            result[key+2]=(F,np.diag(M),dual@M@dual.T)
    return result


def gradients(x):
    def nu(u):
        a,b,c,d,r,s,t,h=u
        return np.array([a*(d*t-c*r), b*(d*h-c*s)])-SIG*(a*c+b*d)
    def jac(u):
        return np.column_stack([nu(u+1.e-24j*e).imag/1.e-24 for e in np.eye(8)])
    T=x[None,:]*np.sin(np.arange(16).reshape(2,8))
    analytic=law.hess_vec(x[None],T[None])[0]
    h=sum((jac(x+1.e-4*t)[j]-jac(x-1.e-4*t)[j])/2.e-4 for j,t in enumerate(T))
    return abs(jac(x)-law.derivatives(x[None])[1][0]).max(),abs(h-analytic).max()


def lyapunov(G,kappa):
    Q=np.array([[1.,-.47],[-.47,.8]])
    e=float(rate(AGE))
    out=[]
    for beta in (.5,.7,.9,.99):
        o=law.modes(G[None],np.array([[kappa]]),np.array([e]),np.array([beta]))
        eye=np.eye(2)
        A=np.block([[(1+beta)*eye-(1-beta)*e*kappa*G,-beta*eye],[eye,eye*0]])
        U=np.vstack([(1-beta)*e*G,eye*0])
        Y=solve_discrete_lyapunov(A,U@Q@U.T)
        for i,m in enumerate([1.,o[2],o[3]]):
            obs=(np.linalg.matrix_power(A,i)@Y)[:2,:2]
            check=law.apply(o,Q[None],m)[0]
            out.append(abs(obs-check).max()/abs(obs).max())
    return max(out)


def kernel():
    errors=[]
    for a,b in [(.3,-1.3),(1.,1.),(0.,0.),(-5.,8.),(.1,.2),(-2.,-2.001)]:
        def f(t):
            return (expit(t+a)-(t>0))*(expit(t+b)-(t>0))
        q=sum(quad(f,lo,hi,epsabs=1e-13,epsrel=1.e-13)[0] for lo,hi in [(-60,0),(0,60)])
        k=lambda a:2*np.log(2*np.cosh(a/2))-1
        z=2. if a==b else (a-b)/np.tanh(.5*(a-b))
        errors.append(abs(q-(k(a)+k(b)+2-z)/2))
    return max(errors)


def audit(folder,n):
    c=np.load(folder/'cut.npz')
    allstate=c['state'][c['ok']]
    x,m,v,mu,perm=decode(allstate)
    np.testing.assert_allclose(encode(x,mu,perm),allstate[:,0],atol=2.e-14)
    D=law.FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    x=law.recenter(x,D)
    _,J,G,dual=law.basis(x,D)
    worst=np.argmin(x[:,:2]*x[:,2:4])//2
    idx=np.unique(np.r_[np.arange(min(n,len(x))),worst])
    analytic=[]
    direct=[]
    for i in idx:
        reference=polar(x[i],J[i],dual[i])
        k=np.array(list(reference))
        rep=lambda a:np.repeat(a[i:i+1],len(k),axis=0)
        vals=[]
        for nr,nv in [(10,32),(32,80)]:
            raw=law.moments(rep(x),rep(J),rep(dual),k,nr,nv)
            vals.append([np.max(np.abs(a-b).reshape(len(k),-1).max(1)/np.abs(b).reshape(len(k),-1).max(1))
                         for a,b in zip(raw,map(np.array,zip(*reference.values())))])
        direct.append(vals)
        analytic.append([*gradients(x[i]),lyapunov(G[i],1/(8*np.sqrt(np.pi)*geometry(x[i])[0][0]))])
    res=np.max(direct,0)
    print('polar checks n=',len(idx),'including smallest slope. Max relative F,Q,C native and high-resolution',res)
    aux=np.r_[np.max(analytic,0),kernel()]
    print('maximum derivative, Hessian absolute, Lyapunov relative, paired kernel absolute',aux)
    assert max(aux)<1e-7 and np.max(res[0])<.005 and np.max(res[1])<1.e-6
    k=['N','D','F','Q','H','L','M','P','MPair','PPair','W']
    cfg=np.tile([ARMS[a] for a in k],(len(idx[:5]),1))
    state=np.repeat(allstate[idx[:5]],len(k),axis=0)
    pred=forecast(state,cfg)
    swapped=forecast(state[:,:,PERM[1]],cfg)
    err=abs(swapped['weights']-pred['weights'][:,:,PERM[1]]).max()
    print('permutation equivariance max',err)
    assert err<1.e-10
    finer=forecast(state,cfg,nr=20,nv=56,block=32)
    for name in ['weights','model']:
        left,right=pred[name][:,-1],finer[name][:,-1]
        print('32-step dense quadrature vs 64-step main max',name,abs(left-right).max())
    print('sensitivity of error forecasts by arm',k,np.round((pred['model'][:,-1,0]/finer['model'][:,-1,0]).reshape(-1,len(k)).mean(0),5))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--n',type=int,default=3)
    a=p.parse_args()
    audit(HERE if a.held else CACHE,a.n)
