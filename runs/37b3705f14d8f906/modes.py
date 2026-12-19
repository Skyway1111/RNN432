"""Inspect the terminal and earlier uses in the initial probability-feedback basis."""
import numpy as np
from base import AGE,D,R,read
from flow import ETA,inv
from predict import STOPS
from trial import ARMS


def cos(x,y):
    return (x@y)/np.linalg.norm(x)/np.linalg.norm(y)


def measure(i):
    pre=read("prior",i)
    w,m,v=read("start",i)["state"]
    p=inv(v,0)
    q=np.sqrt(p)
    H=pre["H"]
    f=pre["mean"]
    a,b=np.zeros((2,D))
    a[R]=f[1,R]
    b[R]=f[0,R]-a[R]
    u,z=np.linalg.eigh(q[:,None]*H*q)
    gram=np.stack([q*a,q*b])@z
    t0=ETA[0]*u
    response=np.zeros_like(u)
    r=0.
    for t,eta in enumerate(ETA[:128]):
        r=.9*r+.1*(1.-response*u)
        response=response*(1.-.001*eta)+eta*r
    num=gram*response
    # Shift due to ordinary random forcing without feedback.
    pred=read("matched2_",i)
    obs=read("trial2_",i)
    actual=np.stack([.5*(obs["states"][-1,ARMS.index(k),0,0]-obs["states"][-1,ARMS.index(k),1,0])/q for k in ("F","H9")])
    h=pred["d"][-1,-2:]/q
    print(i,"Pcos blind raw, filtered, matched H, observed",*(round(cos(*t),4) for t in (gram,num,h,actual)))
    table=[]
    for lo,hi in zip([-.01,1e-5,.0001,.001,.01,.1,1],[1e-5,.0001,.001,.01,.1,1,100]):
        mask=(lo<t0)&(t0<=hi)
        def row(x):
            a,b=x[:,mask]
            return [a@a,b@b,a@b]
        table.append([mask.sum(),*row(gram),*row(num),*row(actual@z)])
    return np.array(table)


if __name__=="__main__":
    s=np.mean([measure(i) for i in range(-1,-9,-1)],axis=0)
    print("freq count f H9 cross; raw mean, blind, observed")
    print(s)
    print("total",s.sum(0))
