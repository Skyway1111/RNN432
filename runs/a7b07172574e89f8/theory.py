"""Limiting forces, impulse response, and the finite-activation correction."""
import numpy as np

from base import A,B,C,D,E,J,K,L,STAR,eta

SQ2=np.sqrt(2.)
R=SQ2-1
Z=4*np.sqrt(2*np.pi)
DOSE=.10
SITES=('L','C','K','D','mL','mC','mK','mD')
WEIGHTS=(L,C,K,D)
NAMES=('N',)+tuple(s+t for s in SITES for t in ('+','-'))

def qpair(l):
    l=np.asarray(l)
    h=np.hypot(1.,l)
    q=np.where(l<=-1,-1/(h-l),np.where(l<0,h-SQ2+R*l,R*(l-1)))
    u=np.where(l<=-1,-1/(h*(h-l)),np.where(l<0,l/h+R,R))
    return q/Z,u/Z

def zero_pressure(w):
    a,b,c,k,l,j,d,e=w.T
    theta=-a*c/b
    delta=-j*b/a
    # For a<0, L>1, δ<0, K<0, θ in [0,1]. Report extrapolations.
    return R*l-SQ2+(1-l*theta)/np.hypot(1,theta)-(delta+np.hypot(1,delta))

def impulses(s,t,steps=64):
    """One expected shock, then zero gradients. Diagonal Adam state is retained."""
    w,m,v=np.moveaxis(s,-2,0)
    a,b,c,k,l,j,d,e=np.moveaxis(w,-1,0)
    q,u=qpair(l)
    g=np.zeros_like(w)
    g[...,A]=-d*q+c*np.log(2)/(2*np.pi*b)
    g[...,L]=-a*d*u
    g[...,D]=-a*q
    y=w.copy()
    first=None
    t=np.asarray(t)[...,None]
    for i in range(steps):
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        rate=eta(t+i)
        y=(1-.001*rate)*y-rate*m*np.array([1,1,1,1,1,1,2,2])/((np.sqrt(v/(1-.999**(t+i+1)))+1e-8)*(1-.9**(t+i+1)))
        if i==0:
            first=y.copy()
        g=0.
    return first,y

def edits(s,t):
    """Match ∥ΔW∥2 in the original ten parameters after 64 zero-input Adam steps."""
    w,m,v=s
    z=np.repeat(s[None],len(NAMES),axis=0)
    i=np.arange(64)
    lr=eta(t+i)
    decay=np.cumprod((1-.001*lr)[::-1])[::-1]
    eps=np.sqrt(v[None]*.999**(1+i[:,None])/(1-.999**(1+t+i[:,None])))+1e-8
    factor=np.sum((lr*.9**(i+1)*np.r_[decay[1:],1]/(1-.9**(1+t+i)))[:,None]/eps,axis=0)
    sign=np.array([1,-1])
    for j,k in enumerate(WEIGHTS):
        scale=SQ2 if k==D else 1.
        z[2*j+1:2*j+3,0,k]+=sign*DOSE*scale
        z[2*j+9:2*j+11,1,k]-=sign*decay[0]*DOSE/(factor[k]*scale)
    return z
