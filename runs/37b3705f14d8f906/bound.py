"""A tied Jacobian constrains the sum of two partial teaching forces."""
import numpy as np
from base import D,R,dot
from flow import Point
from lesson import triple

CUTS = np.array([.0001,.001,.01,.025,.05,.10,.25,1.])


def certificate(w,x,p,K):
    """Same-design Cauchy certificate for the full label, before any learning."""
    T = triple(x)
    power = dot(T,T).mean()
    f10 = np.zeros(256)
    f9 = f10.copy()
    for j in range(0,len(x),1024):
        a = Point(w,x[j:j+1024])
        f,g = a.force(T[j:j+1024],"T",split=True)
        f10 += g
        f9 += f[R]-g
    q = np.sqrt(p[R])
    lam,V = np.linalg.eigh(10*K[R,R]*np.outer(q,q))
    u,v = (np.stack([f10,f9])*q*(1024/len(x)))@V
    upper = np.sum((u+v)**2/np.maximum(lam,1.e-12))
    if upper>power+1.e-8:
        raise ArithmeticError(("projection",upper,power))
    out = []
    for cap in CUTS:
        sel = lam<=cap
        a,b = u[sel],v[sel]
        aa,bb,ab = a@a,b@b,a@b
        rhs = np.sqrt(max(0.,power*((lam[sel]*a)@a)))
        if aa+ab>rhs+1e-10:
            raise ArithmeticError(("cross",aa+ab,rhs))
        out.append([sel.sum(),aa,bb,ab,rhs,u@u,v@v,u@v,power,upper])
    return np.array(out)


if __name__=="__main__":
    import sys
    from az import response
    from base import read,panel
    from flow import inv,matrices
    from predict import design
    rows = []
    for i in map(int,sys.argv[1:]):
        w,_,v = read("start",i)["state"]
        x = design(panel(i,2),12)
        h,k = response.curvature(matrices(w),x)
        r = certificate(w,x,inv(v,0),k)
        print(i,np.round(r[:,4]/np.maximum(r[:,1],1e-12),3))
        rows.append(r)
    m = np.mean(rows,axis=0)
    print("count F H9 dot bound allF allH9 allDot power project",m)
    print("fraction proven",np.mean(np.array(rows)[:,:,4]<np.array(rows)[:,:,1],axis=0))
