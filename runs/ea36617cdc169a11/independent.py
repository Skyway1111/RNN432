"""Independent numerical checks of the onset and finite training intervention."""
from functools import cache

import numpy as np
from scipy.special import expit
from scipy.optimize import brentq

from az import centers as c
from law import symmetric, derivative, critical


@cache
def grid(n):
    u,w = np.polynomial.legendre.leggauss(n)
    r = 6*(1+u)
    return u,w,r,6*w*r*r*np.exp(-.5*r*r)


def angular(A,B,lam,n):
    """Angular and radial quadrature of each margin, separately on true ReLU sectors."""
    u,w,r,wr = grid(n)
    S=A+B
    gA=gB=0.
    gL=[]
    for s in (1.,-1.):
        gL.append(0.)
        for side, active, other in [(1.,A,B),(-1.,B,A)]:
            cut=np.arctan(s+side*lam/other)
            spans=[(np.arctan(s),cut),(cut,side*np.pi/2)]
            for mode,(lo,hi) in enumerate(spans):
                theta=(lo+hi+(hi-lo)*u)/2
                x=np.cos(theta)
                d=abs(np.sin(theta)-s*x)
                m=S*d if mode==0 else active*d+lam*x
                force=(expit(-m[:,None]*r)@wr)*w*abs(hi-lo)/(4*np.pi)
                if not mode or side>0:
                    gA+=d@force
                if not mode or side<0:
                    gB+=d@force
                if mode:
                    gL[-1]+=x@force
    return gA,gB,gL


def speed(S,lam,x,y,dose,n):
    t=symmetric(S,lam,x,y)[0]
    a,b,p,q=t[:4]
    A,B=a*p,b*q
    dA,dB,dl=angular(A,B,lam,n)
    swap=(dA-dB)*A*B/S
    dA+=(dose-1)*swap/A
    dB-=(dose-1)*swap/B
    # Differentiate the geometry directly, then project all eight coordinates.
    def fn(w):
        a,b,p,q=w[:4]
        A,B=a*p,b*q
        U=w[4:6]*p*w[:2]
        V=w[6:8]*q*w[:2]
        h=(V-U)/(A+B)
        return np.r_[A,B,U+A*h,h]
    J=np.stack([np.imag(fn(t+1.e-20j*d))/1.e-20 for d in np.eye(8)],1)
    N=J[4:]
    D=np.array([1,1,2,2,1,1,1,1])/np.linalg.norm(N,axis=0)
    v=D*(J[:4].T@[dA,dB,*dl])
    v-=D*(N.T@np.linalg.solve((N*D)@N.T,N@v))
    return np.array([v[0]/a-v[1]/b,v[2]/p-v[3]/q])


def threshold(S,dose,n):
    def fn(l):
        h=1.e-4
        jac=np.column_stack([(speed(S,l,x,y,dose,n)-speed(S,l,-x,-y,dose,n))/(2*h)
                             for x,y in [(h,0.),(0.,h)]])
        return np.linalg.eigvals(jac).real.max()
    return brentq(fn,6.,28.,xtol=1e-7)


def independent_roots():
    print("thresholds S, multiplier, closed steep, finite az.centers, direct polar 96 and 160 nodes")
    for S in [24,48,96]:
        for d in [1,2]:
            full=brentq(lambda l:np.linalg.eigvals(derivative(S,l,d,True)).real.max(),6.,28.)
            coarse=threshold(S,d,96)
            direct=threshold(S,d,160)
            print(S,d,critical(S,d),full,coarse,direct)
            np.testing.assert_allclose([coarse,full],direct,atol=1e-4,rtol=1e-6)


if __name__=="__main__":
    independent_roots()
