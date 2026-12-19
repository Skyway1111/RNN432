"""Check coincident root handling without changing either frozen method."""
import numpy as np
from scipy.special import ndtr
from az.estimators.rank import integrate
from common import W
import refine


def duplicate():
    a = np.zeros(16)
    a[:2]=1
    r=np.zeros((16,16))
    r[2,:2]=[1,-1]
    o=np.zeros((10,16))
    o[8,2]=1
    w=W(a,r,o)
    x=np.array([[2.,1.,-2.,-2.,-2.,-2.,-2.,-2.,-1.,-1.]])
    idx=np.array([[0,1,8]],np.int32)
    p=refine.sweep(w,x,idx,8.)[0,:3]
    v=integrate(w,x,idx,high=8.)[0,:3]
    truth=np.array([0.,0.,ndtr(-2)/ndtr(1)])
    print("duplicate columns +1,-1 into zero: refined, old, true",p,v,truth)
    np.testing.assert_allclose(v,truth,atol=1e-14)
    return w


if __name__=="__main__":
    w=duplicate()
    for n in (1,8,64):
        x,idx,_,s,f,h=refine.grid(n)
        print("degenerate network level",n,"refined",refine.estimate(w,900000*n),"truth",.1)
