"""P5 follow-up. Vary only inverse temperature at fixed paired radii and label term."""
from unittest.mock import patch
import argparse
import numpy as np

from bridge import forward,softmax,backward,step,field
import drift
from trial import AGE,TMP,geom,reset,twin_laws
from study import sample,seal
from law import pressure

STEPS=(0,1,4,16,64)
LEVELS=(0.,4.,12.,32.,100.)


def design(z,levels=LEVELS):
    ab=geom(z[:,0])[2]
    levels=np.asarray(levels)
    return np.where(levels==0,1.,levels/ab.sum(1,keepdims=True))


def predict(z,kappa):
    arms=reset(z).repeat(kappa.shape[1]*2,axis=0)
    k=kappa.ravel().repeat(2)[:,None]
    laws=np.tile([5,6],kappa.size)
    ff=drift.field
    cov=drift.covariance
    def thermal(x,ab,lam,law):
        return ff(x,ab*k,lam*k,law)
    def shift(H,S,G,eta,law,feedback):
        V,e,ok=cov(k*H,k*S,G/k[:,:,None],eta,law,feedback)
        return V,e/(k*k),ok
    _,_,ab,_,_,c,_,lam=geom(arms[:,0])
    first=pressure(ab*k,c,np.maximum(lam,0)*k,laws)
    return arms,k,laws,thermal,shift,first


def forecast(z,age,levels=LEVELS):
    kappa=design(z,levels)
    arms,k,laws,thermal,shift,first=predict(z,kappa)
    with patch.object(drift,"TAPS",STEPS),patch.object(drift,"field",thermal),patch.object(drift,"covariance",shift):
        pred,stats,_=drift.integrate(arms,age,laws)
    return kappa,pred.reshape(len(z),len(levels),2,len(STEPS),10),first.reshape(len(z),len(levels),2,2),stats[:,-1,-2]


def trial(seed,age,z,kappa):
    x0=reset(z)
    state=np.tile(x0[None,None],(len(kappa),2,1,1))
    saved=[state[:,:,0].copy()]
    rng=np.random.default_rng([seed,2,2,age,9])
    pairs=twin_laws(2)
    for j in range(1,STEPS[-1]+1):
        xy=rng.standard_normal((1024,2))
        labels=(xy[:,1]<xy[:,0]).astype(int)
        r2=(xy*xy).sum(1,keepdims=True)
        x=xy*np.sqrt(r2.mean()/r2)
        for h,temp in enumerate(kappa):
            for law,(r,p) in enumerate(pairs):
                theta=state[h,law]
                w=field.unpack(theta[0],2,2)
                hidden,u=forward(w,x)
                adj=sum((a*b)*softmax((temp*a)*u) for a,b in zip(r,p))
                adj[np.arange(len(labels)),labels]-=r@p
                g=backward(w,x,hidden,adj)
                step(theta,g,age+j-1,2)
        if j in STEPS: saved.append(state[:,:,0].copy())
    return np.stack(saved,2)


def report(pred,true,first,kappa):
    measured=geom(true)[6]
    expected=geom(pred)[6]
    Y=measured[:,:,0]-measured[:,:,1]
    P=expected[:,:,0]-expected[:,:,1]
    print("median k",np.median(kappa,0),"ΔF0",(first[:,:,0]-first[:,:,1]).mean((0,2)))
    print("mean A−B at",STEPS,"by level",Y.mean((0,3)))
    print("mean predicted",P.mean((0,3)))
    print("fraction positive",np.mean(Y[:,:,-1].mean(2)>0,0))
    print("rms",np.mean((Y-P)**2,(0,3))**.5)


if __name__=="__main__":
    for age in AGE:
        seeds,z=sample(TMP/"dev",age)
        z=z[:6]
        k,pred,first,fail=forecast(z,age)
        true=np.stack([trial(s,age,w,q) for s,w,q in zip(seeds,z,k)])
        print("age",age,"failed",fail.sum())
        report(pred,true,first,k)
