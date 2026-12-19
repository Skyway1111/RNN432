"""Secondary closed form retaining finite angular factors, checked after P1."""
import numpy as np
from scipy.special import gamma,zeta

from study import sample
from trial import TMP,AGE,geom
from law import const


def upper(ab,c,lam,nu):
    # Sender index and three separate controls. The quadratic is 1 + t^2
    # multiplied by y², where the outer logit margin is λ/sqrt(Q).
    eta=lambda s:(1-2.**(1-s))*zeta(s)
    total=0
    qmax=0
    for sign in (1,-1):
        D=ab[:,0:1] if sign>0 else ab[:,1:2]
        y=1-D/ab.sum(1,keepdims=True)
        r=lam/D
        a=1+(c-sign*r)**2
        b=(c-sign*r)*sign*r
        q=y*y+((c-sign*r)*y+sign*r)**2
        qmax=np.maximum(qmax,np.maximum(r*r,q))
        if nu==1:
            integ=(np.sqrt(q)-r)/a-b/(a*np.sqrt(a))*(np.arcsinh((a*y+b)/r)-np.arcsinh(b/r))
        if nu==2:
            integ=y*y/2
        if nu==4:
            integ=a*y**4/4+2*b*y**3/3+r*r*y*y/2
        total+=integ/D
    approx=const(nu)*gamma(nu+1)*eta(nu+1)*total/(2*np.pi*lam**nu)
    bound=nu*(nu+1)*(nu+2)*eta(nu+3)/(4*eta(nu+1))*qmax/lam**2
    return approx,bound


def main():
    print("Post hoc. Correct outer sectors only. Nominal law before batch normalization.")
    for age in AGE:
        seeds,z=sample(TMP/"held",age)
        _,_,ab,l,h,c,width,lam=geom(z[:,0])
        f=np.load(TMP/"held"/f"forecast{age}.npz")
        for j,nu in enumerate((2,1,4)):
            val=f["pI"][:,j]
            est,bound=upper(ab,c,lam,nu)
            rel=abs(est/val-1)
            naive=abs(f["asympt"][:,j]/val-1)
            reduction=(1-val/est)
            print("age",age,"nu",nu,"columns",val.size,"naive abs median",np.median(naive),
                  "finite rel abs median/p90/max",np.quantile(rel,[.5,.9,1.]),
                  "median bound",np.median(bound),"max bound violation",np.max(reduction-bound),
                  "min upper slack",reduction.min())
            assert np.all(reduction>=-1e-8) and np.all(reduction<=bound+1e-8)


if __name__=="__main__":
    main()
