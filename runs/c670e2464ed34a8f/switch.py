"""A single ray has one positive margin where the twin ordering changes."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from trial import twin_laws


def audit():
    data=twin_laws(2)
    r=np.stack([u*np.sqrt(2.) for u,_ in data])
    p=np.stack([w for _,w in data])
    m=np.array([np.sum(p*r**k,axis=1) for k in range(1,5)])
    n=2
    assert abs(m[1]-n).max()<1e-14 and abs(m[0]-np.sqrt(np.pi/2)).max()<1e-14
    mu=m[0,0]
    a,b=r.prod(1)
    C=a+b+2*n
    D=n*(a+b)+2*a*b
    q0=np.pi*np.sqrt(C/D)
    lo,hi=r[0]
    h=p[0,1]*hi/(p[0,0]*lo)*(1+np.exp(-q0*lo))*np.exp(-(hi-lo)*q0)
    Amax=lo+(hi-lo)*h/(1+h)
    Bmin=r[1,0]*expit(q0*r[1,0])
    assert Amax<Bmin
    print("Physical radii",r,"probabilities",p,"moments 1..4",m)
    print("pA pB C D q0, slope upper A lower B",a,b,C,D,q0,Amax,Bmin)
    def contrast(q):
        y=(p*r*expit(-q*r)).sum(1)
        return y[0]-y[1]
    qstar=brentq(contrast,q0,20,xtol=1e-14)
    print("single positive switch",qstar,"G differences at q0, q*, 20",
          contrast(q0),contrast(qstar),contrast(20))
    q=np.array([.1,1.,q0,qstar,8.,20.,80.])
    w2=(np.pi*np.arange(1,8192,2))**2
    x=q[:,None]**2/w2
    prod=(1+x[:,:,None]*r.reshape(1,1,-1)**2).prod(2)
    value=-2*q*(n-mu**2)*(b-a)/mu**2*((x*(C-D*x)/(w2*prod)).sum(1))
    diff=abs(value-np.array([contrast(v) for v in q]))
    print("odd-frequency sum 4096 term max absolute error",diff.max())
    assert diff.max()<1e-7
    print("at q=0 cubic coefficient",(m[3,0]-m[3,1])/48)


if __name__=="__main__":
    audit()
