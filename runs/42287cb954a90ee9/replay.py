"""Independent NumPy continuation in a signed 8-coordinate parameterization."""
import argparse

import numpy as np
from scipy.special import expit

from common import AGE, CACHE, CHECK, HERE, NAMES, SIG, decode, encode, rate

TEST=['N','M','P','D','Db','Da','Ds','Dt']


def residual(x):
    p,q,e,f,r,t,u,v=x.T
    S=p*e+q*f
    c=np.column_stack([p*(f*u-e*r),q*(f*v-e*t)])/S[:,None]
    return S,c


def batch_gradient(x,a,b):
    R=x[:,4:].reshape(-1,2,2)
    w=x[:,:2]*SIG
    d=x[:,2:4]*-SIG
    h=np.maximum(a[:,:,None]*w[:,None],0.)
    T=np.maximum(h@R.transpose(0,2,1)+b[:,:,None]*w[:,None],0.)
    logit=np.einsum('ijk,ik->ij',T,d)
    g=expit(logit)-(a>b)
    delta=g[:,:,None]*d[:,None]*(T>0)
    grad_in=((delta*b[:,:,None]+(delta@R)*a[:,:,None]*(h>0)).mean(1))*SIG
    grad_d=-(g[:,:,None]*T).mean(1)*SIG
    grad_R=(delta.transpose(0,2,1)@h).reshape(-1,4)/a.shape[1]
    return np.column_stack([grad_in,grad_d,grad_R])


def correction(x,a,b,edits):
    S,c=residual(x)
    u=abs(a)
    center=np.where(a>0,c[:,:1],c[:,1:])
    g=u*(expit(S[:,None]*(center*u-b))-(a>b))
    obs=np.stack([(g*(a*s>0)).mean(1) for s in SIG],1)
    # Logistic even-moment expansion, independent of the training quadrature.
    h=np.hypot(1,c)
    z=-(np.pi/(S[:,None]*h))**2*.5
    expectation=1+z*(1/3+z*(7/30+z*(31/126+z*127/360)))
    mu=(c/h*expectation-SIG/np.sqrt(2))/np.sqrt(8*np.pi)
    delta=mu-obs
    delta[1:]+=edits
    a=x[:,:2]
    d=x[:,2:4]
    R=x[:,4:].reshape(-1,2,2)
    total=(delta*c).sum(1,keepdims=True)
    da=delta*c*S[:,None]/a-total*d
    dd=np.einsum('ijk,ik->ij',R,delta*a)*(-SIG)-total*a
    dR=(d*-SIG)[:,:,None]*(delta*a)[:,None]
    return np.column_stack([da,dd,dR.reshape(-1,4)])


def replay(seed,initial,forcing,steps):
    x,m,v,mu,ix=decode(np.repeat(initial[None],len(TEST),axis=0))
    rng=np.random.default_rng([seed,1])
    paths=[]
    errors=np.zeros(len(TEST))
    for j in range(steps):
        a,b=rng.standard_normal((2,1024))
        X=np.repeat(a[None],len(x),axis=0)
        Y=np.repeat(b[None],len(x),axis=0)
        u=abs(a[:512])
        y=b[:512]
        X[1:3,:512]=u
        X[1,512:]=-u
        Y[1,512:]=-y
        X[2,512:]=-np.where(y>0,y,u)
        Y[2,512:]=-np.where(y>0,u,y)
        g=batch_gradient(x,X,Y)
        vg=g.copy()
        vg[1:3]=batch_gradient(x[1:3],np.tile(a,(2,1)),np.tile(b,(2,1)))
        v+=.001*(vg*vg-v)
        block=j//16 if j<64 else 3+j//64
        g[3:]+=correction(x[3:],a,b,forcing[block])
        m+=.1*(g-m)
        t=j+AGE+1
        r=rate(t-1)
        x*=1-r*.001
        mu*=1-r*.001
        x-=r*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1.e-8)*np.array([1,1,2,2,1,1,1,1])
        if j>=2048:
            c=residual(x)[1]
            errors+=abs(np.arctan(c)-np.arctan(SIG)).sum(1)/(2*np.pi)
        if j+1 in CHECK:
            paths.append(encode(x,mu,ix))
    return np.array(paths),errors/2048


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--steps',type=int,default=4096,choices=CHECK.tolist())
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    cp=np.load(folder/'cut.npz')
    ft=np.load(folder/'future.npz')
    v=ft['state']
    agg=ft['sums']
    sched=np.load(folder/'forecast.npz')['bias']
    arms=[NAMES.index(s) for s in TEST]
    diffs=[]
    for j,i in enumerate(np.flatnonzero(cp['ok'])[:a.n]):
        seed=int(cp['seeds'][i])
        path,err=replay(seed,cp['state'][i],sched[j],a.steps)
        d=abs(path-v[j,:len(path)][:,arms,0]).max(axis=(0,2))
        diff=abs(agg[j,-1,arms,0]/2048-err) if a.steps==4096 else np.zeros_like(err)
        print('replay',seed,'max W by arm',d,'error max',max(diff),flush=True)
        diffs.extend([max(d),max(diff)])
    print('independent continuation',TEST,a.steps,'max',max(diffs))
    assert max(diffs)<1e-8


if __name__=='__main__':
    main()
