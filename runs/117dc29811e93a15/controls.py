"""Cheap rivals. These include full hit quadratures and a Gaussian approximation."""
import itertools
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc

def sobol(key,dim,target):
    rng=np.random.default_rng(key)
    engine=qmc.Sobol(dim,bits=52,rng=rng)
    return ndtri(engine.random_base2(int(target-1).bit_length()))

def order_moments():
    # X1 largest, X2 second, two exchangeable lowers. Integrate out X2.
    t,w=np.polynomial.legendre.leggauss(96)
    t=t*9
    f,g=ndtr(t),ndtr(-t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    weight=12*w*9*g*f*f*phi
    m=np.column_stack([phi/g,t,-phi/f,-phi/f])
    mu=weight@m
    q=m.T@(weight[:,None]*m)
    np.fill_diagonal(q,weight@np.column_stack([1+t*phi/g,t*t,1-t*phi/f,1-t*phi/f]))
    assert abs(weight.sum()-1)<2e-13 and abs(np.trace(q)-4)<2e-13
    return mu,q-np.outer(mu,mu)

def normal_win(mean,cov,y,independent=False):
    # Plackett path from independent to all three correlations at once.
    sd=np.sqrt(np.maximum(np.diag(cov),0))
    if (sd==0).any():
        ties=np.arange(3)>=y
        return float(((mean>0)|((mean==0)&ties))[sd==0].all())*ndtr(mean[sd>0]/sd[sd>0]).prod()
    z=mean/sd
    p=ndtr(z).prod()
    if independent:return p
    corr=cov/np.outer(sd,sd)
    for i,j,k in [(0,1,2),(0,2,1),(1,2,0)]:
        r=NODE*corr[i,j]
        a=NODE*corr[i,k]
        b=NODE*corr[j,k]
        v=1-r*r
        f=np.exp(-.5*(z[i]**2+z[j]**2-2*r*z[i]*z[j])/v)/(2*np.pi*np.sqrt(v))
        m=((a-r*b)*z[i]+(b-r*a)*z[j])/v
        q=1-(a*a+b*b-2*r*a*b)/v
        p+=corr[i,j]*(WT@(f*ndtr((z[k]-m)/np.sqrt(np.maximum(q,1e-30)))))
    return p

GL,WGL=np.polynomial.legendre.leggauss(24)
NODE=1-((GL+1)/2)**2
WT=(GL+1)/2*WGL
MU,COV=order_moments()

def covariance(w):
    wi=w[:4]
    wh=w[4:20].reshape(4,4)
    wo=w[20:].reshape(4,4)
    results=[]
    for k,y in itertools.permutations(range(4),2):
        order=[k,y]+[j for j in range(4) if j not in (k,y)]
        idx=np.argsort(order)
        m=MU[idx]
        c=COV[np.ix_(idx,idx)]
        h=np.zeros(4)
        v=np.zeros((4,4))
        r=np.zeros((4,4))
        A=np.zeros((4,4))
        for t in range(4):
            # Frozen rank-mean gate and a moment-propagating alternative.
            A=wh@A
            A[:,t]+=wi
            A[A@m<=0]=0
            u=wh@h+wi*m[t]
            x=wh@r
            b=np.outer(wi,x[:,t])
            S=wh@v@wh.T+b+b.T+np.outer(wi,wi)*c[t,t]
            sd=np.sqrt(np.maximum(S.diagonal(),1e-30))
            gate=ndtr(u/sd)
            h=u*gate+sd*np.exp(-.5*(u/sd)**2)/np.sqrt(2*np.pi)
            r=(x+np.outer(wi,c[t]))*gate[:,None]
            v=S*np.outer(gate,gate)
            np.fill_diagonal(v,np.maximum(0,u*h+S.diagonal()*gate-h*h))
        L=wo[y]-np.delete(wo,y,axis=0)
        z=wo@A@m
        frozen=normal_win(L@A@m,L@A@c@A.T@L.T,y) if np.any(A) else float(y==0)
        results.append([float(z.argmax()==y),frozen,normal_win(L@h,L@v@L.T,y,True),normal_win(L@h,L@v@L.T,y)])
    return np.mean(results,axis=0)
